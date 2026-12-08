#include "sumire_handwrite.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace sumire::handwrite {

namespace {

constexpr float kJumpClamp = 3.0f;
constexpr float kMinYSpan = 0.28f;

struct Point2D {
    float x;
    float y;
};

inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

void resample_stroke(
    const std::vector<Point2D>& pts,
    float step,
    int min_pts,
    std::vector<Point2D>& out) {
    out.clear();
    const int n = static_cast<int>(pts.size());
    if (n <= 0) return;
    if (n == 1) {
        out.assign(min_pts, pts[0]);
        return;
    }

    std::vector<float> cum(n, 0.0f);
    for (int i = 1; i < n; ++i) {
        float dx = pts[i].x - pts[i - 1].x;
        float dy = pts[i].y - pts[i - 1].y;
        cum[i] = cum[i - 1] + std::hypot(dx, dy);
    }
    const float total = cum.back();
    if (total < 1e-6f) {
        out.assign(min_pts, pts[0]);
        return;
    }

    const int n_out = std::max(min_pts, static_cast<int>(std::ceil(total / step)) + 1);
    out.resize(n_out);
    int seg = 0;
    for (int i = 0; i < n_out; ++i) {
        float target = (n_out > 1) ? (total * static_cast<float>(i) / static_cast<float>(n_out - 1)) : 0.0f;
        while (seg + 1 < n - 1 && cum[seg + 1] < target) {
            ++seg;
        }
        float seg_len = cum[seg + 1] - cum[seg];
        float frac = (seg_len > 1e-8f) ? clampf((target - cum[seg]) / seg_len, 0.0f, 1.0f) : 0.0f;
        out[i].x = pts[seg].x + (pts[seg + 1].x - pts[seg].x) * frac;
        out[i].y = pts[seg].y + (pts[seg + 1].y - pts[seg].y) * frac;
    }
}

}  // namespace

int extract_features(
    const StrokePoint* points,
    int num_points,
    std::vector<float>& out_feats,
    float resample_step,
    int max_frames) {
    out_feats.clear();
    if (!points || num_points <= 0) {
        out_feats.assign(kFeatureDim, 0.0f);
        return 1;
    }

    // Group contiguous points sharing the same stroke_id
    std::vector<std::vector<Point2D>> strokes;
    float y_min = std::numeric_limits<float>::max();
    float y_max = std::numeric_limits<float>::lowest();

    int32_t cur_sid = points[0].stroke_id;
    strokes.emplace_back();
    for (int i = 0; i < num_points; ++i) {
        if (i > 0 && points[i].stroke_id != cur_sid) {
            if (!strokes.back().empty()) {
                strokes.emplace_back();
            }
            cur_sid = points[i].stroke_id;
        }
        float x = points[i].x;
        float y = points[i].y;
        strokes.back().push_back(Point2D{x, y});
        if (y < y_min) y_min = y;
        if (y > y_max) y_max = y;
    }
    if (strokes.empty() || strokes[0].empty()) {
        out_feats.assign(kFeatureDim, 0.0f);
        return 1;
    }

    const float y_mid = 0.5f * (y_min + y_max);
    const float scale = std::max(y_max - y_min, kMinYSpan);
    const float inv_scale = 1.0f / scale;
    const float x_origin = strokes[0][0].x;

    // Normalize strokes & measure total normalized arc length
    float total_arc = 0.0f;
    for (auto& st : strokes) {
        for (size_t i = 0; i < st.size(); ++i) {
            st[i].x = (st[i].x - x_origin) * inv_scale;
            st[i].y = (st[i].y - y_mid) * inv_scale;
            if (i > 0) {
                total_arc += std::hypot(st[i].x - st[i - 1].x, st[i].y - st[i - 1].y);
            }
        }
    }

    const int budget_pts = std::max(16, max_frames - static_cast<int>(strokes.size()) * 3);
    const float eff_step = std::max(resample_step, total_arc / static_cast<float>(budget_pts));

    std::vector<std::vector<Point2D>> resampled(strokes.size());
    for (size_t s = 0; s < strokes.size(); ++s) {
        resample_stroke(strokes[s], eff_step, 3, resampled[s]);
    }

    out_feats.reserve(static_cast<size_t>(std::min(max_frames, 256)) * kFeatureDim);
    int n_frames = 0;

    float prev_x = resampled[0][0].x;
    float prev_y = resampled[0][0].y;
    float prev_sin = 0.0f;
    float prev_cos = 1.0f;

    auto push_row = [&](float f0, float f1, float f2, float f3, float f4,
                        float f5, float f6, float f7, float f8, float f9) {
        out_feats.push_back(f0);
        out_feats.push_back(f1);
        out_feats.push_back(f2);
        out_feats.push_back(f3);
        out_feats.push_back(f4);
        out_feats.push_back(f5);
        out_feats.push_back(f6);
        out_feats.push_back(f7);
        out_feats.push_back(f8);
        out_feats.push_back(f9);
        ++n_frames;
    };

    for (size_t s_idx = 0; s_idx < resampled.size() && n_frames < max_frames; ++s_idx) {
        const auto& st = resampled[s_idx];
        const int n = static_cast<int>(st.size());
        if (n <= 0) continue;

        if (s_idx > 0 && n_frames < max_frames) {
            const float jx = st[0].x - prev_x;
            const float jy = st[0].y - prev_y;
            const float jn = std::hypot(jx, jy);
            const float j_sin = (jn > 1e-6f) ? (jy / jn) : 0.0f;
            const float j_cos = (jn > 1e-6f) ? (jx / jn) : 0.0f;
            push_row(
                clampf(jx, -kJumpClamp, kJumpClamp),
                clampf(jy, -kJumpClamp, kJumpClamp),
                clampf(0.5f * (prev_y + st[0].y), -2.0f, 2.0f),
                j_sin,
                j_cos,
                0.0f,
                0.0f,
                0.0f,  // pen_down = 0
                0.0f,
                0.0f);
            prev_x = st[0].x;
            prev_y = st[0].y;
            prev_sin = j_sin;
            prev_cos = j_cos;
        }

        for (int i = 0; i < n && n_frames < max_frames; ++i) {
            const float x = st[i].x;
            const float y = st[i].y;
            const float dx = (i == 0) ? 0.0f : (x - prev_x);
            const float dy = (i == 0) ? 0.0f : (y - prev_y);

            float tx = 0.0f, ty = 0.0f;
            if (i + 1 < n) {
                tx = st[i + 1].x - x;
                ty = st[i + 1].y - y;
            } else if (i > 0) {
                tx = x - st[i - 1].x;
                ty = y - st[i - 1].y;
            }
            const float tn = std::hypot(tx, ty);
            const float st_sin = (tn > 1e-6f) ? (ty / tn) : prev_sin;
            const float st_cos = (tn > 1e-6f) ? (tx / tn) : prev_cos;

            const float d_sin = (i == 0) ? 0.0f : (st_sin - prev_sin);
            const float d_cos = (i == 0) ? 0.0f : (st_cos - prev_cos);

            push_row(
                clampf(dx, -kJumpClamp, kJumpClamp),
                clampf(dy, -kJumpClamp, kJumpClamp),
                clampf(y, -2.0f, 2.0f),
                st_sin,
                st_cos,
                d_sin,
                d_cos,
                1.0f,                          // pen_down = 1
                (i == 0) ? 1.0f : 0.0f,        // stroke_start
                (i == n - 1) ? 1.0f : 0.0f);   // stroke_end

            prev_x = x;
            prev_y = y;
            prev_sin = st_sin;
            prev_cos = st_cos;
        }
    }

    if (n_frames == 0) {
        out_feats.assign(kFeatureDim, 0.0f);
        return 1;
    }
    return n_frames;
}

}  // namespace sumire::handwrite
