#include "sumire_handwrite.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace sumire::handwrite {

namespace {

constexpr float kNegInf = -1e30f;

inline float logsumexp2(float a, float b) {
    if (a <= kNegInf * 0.5f) return b;
    if (b <= kNegInf * 0.5f) return a;
    float m = a > b ? a : b;
    return m + std::log(std::exp(a - m) + std::exp(b - m));
}

struct PrefixHash {
    size_t operator()(const std::vector<uint16_t>& v) const {
        size_t h = 2166136261u;
        for (uint16_t x : v) {
            h ^= static_cast<size_t>(x);
            h *= 16777619u;
        }
        return h;
    }
};

struct BeamVal {
    float pb = kNegInf;
    float pnb = kNegInf;
};

}  // namespace

std::vector<HandwriteCandidate> decode_ctc_prefix_beam(
    const float* log_probs,
    int num_frames,
    int num_classes,
    const std::vector<std::string>& vocab,
    const BeamConfig& cfg,
    int top_k) {
    if (!log_probs || num_frames <= 0 || num_classes <= 1) return {};

    using BeamMap = std::unordered_map<std::vector<uint16_t>, BeamVal, PrefixHash>;
    BeamMap beams;
    beams.reserve(static_cast<size_t>(cfg.beam_width) * 4);
    beams[{}] = BeamVal{0.0f, kNegInf};

    auto add_hyp = [](BeamMap& tbl, std::vector<uint16_t>&& pref, float pb, float pnb) {
        auto it = tbl.find(pref);
        if (it == tbl.end()) {
            tbl.emplace(std::move(pref), BeamVal{pb, pnb});
        } else {
            it->second.pb = logsumexp2(it->second.pb, pb);
            it->second.pnb = logsumexp2(it->second.pnb, pnb);
        }
    };

    std::vector<std::pair<int, float>> top_chars;
    top_chars.reserve(static_cast<size_t>(num_classes));

    for (int t = 0; t < num_frames; ++t) {
        const float* frame = log_probs + static_cast<size_t>(t) * num_classes;
        const float p_blank_t = frame[0];

        // Blank-skip fast path
        if (p_blank_t > cfg.blank_skip_threshold) {
            BeamMap next_beams;
            next_beams.reserve(beams.size() + 4);
            for (const auto& [pref, v] : beams) {
                std::vector<uint16_t> npref = pref;
                add_hyp(next_beams, std::move(npref), logsumexp2(v.pb, v.pnb) + p_blank_t, kNegInf);
            }
            beams.swap(next_beams);
            continue;
        }

        top_chars.clear();
        for (int cid = 1; cid < num_classes; ++cid) {
            if (frame[cid] > -12.0f) {
                top_chars.emplace_back(cid, frame[cid]);
            }
        }
        if (static_cast<int>(top_chars.size()) > cfg.top_chars_per_frame) {
            std::partial_sort(
                top_chars.begin(),
                top_chars.begin() + cfg.top_chars_per_frame,
                top_chars.end(),
                [](const auto& a, const auto& b) { return a.second > b.second; });
            top_chars.resize(static_cast<size_t>(cfg.top_chars_per_frame));
        }

        BeamMap next_beams;
        next_beams.reserve(static_cast<size_t>(cfg.beam_width) * 4);

        for (const auto& [pref, v] : beams) {
            const float p_tot = logsumexp2(v.pb, v.pnb);
            add_hyp(next_beams, std::vector<uint16_t>(pref), p_tot + p_blank_t, kNegInf);

            const int last_c = pref.empty() ? 0 : static_cast<int>(pref.back());
            for (const auto& [cid, lp_c] : top_chars) {
                if (cid == last_c) {
                    if (v.pnb > kNegInf * 0.5f) {
                        add_hyp(next_beams, std::vector<uint16_t>(pref), kNegInf, v.pnb + lp_c);
                    }
                    if (v.pb > kNegInf * 0.5f) {
                        std::vector<uint16_t> ext = pref;
                        ext.push_back(static_cast<uint16_t>(cid));
                        add_hyp(next_beams, std::move(ext), kNegInf, v.pb + lp_c);
                    }
                } else {
                    std::vector<uint16_t> ext = pref;
                    ext.push_back(static_cast<uint16_t>(cid));
                    add_hyp(next_beams, std::move(ext), kNegInf, p_tot + lp_c);
                }
            }
        }

        if (static_cast<int>(next_beams.size()) > cfg.beam_width) {
            std::vector<std::pair<float, BeamMap::iterator>> ranked;
            ranked.reserve(next_beams.size());
            for (auto it = next_beams.begin(); it != next_beams.end(); ++it) {
                ranked.emplace_back(logsumexp2(it->second.pb, it->second.pnb), it);
            }
            std::nth_element(
                ranked.begin(),
                ranked.begin() + cfg.beam_width,
                ranked.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });
            beams.clear();
            for (int i = 0; i < cfg.beam_width; ++i) {
                beams.emplace(ranked[i].second->first, ranked[i].second->second);
            }
        } else {
            beams.swap(next_beams);
        }
    }

    std::vector<HandwriteCandidate> out;
    out.reserve(beams.size());
    for (const auto& [pref, v] : beams) {
        if (pref.empty()) continue;
        std::string text;
        text.reserve(pref.size() * 3);
        for (uint16_t cid : pref) {
            if (cid > 0 && cid < vocab.size()) {
                text += vocab[cid];
            }
        }
        if (!text.empty()) {
            out.push_back(HandwriteCandidate{std::move(text), logsumexp2(v.pb, v.pnb)});
        }
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        return a.score > b.score;
    });
    if (static_cast<int>(out.size()) > top_k) out.resize(static_cast<size_t>(top_k));
    return out;
}

HandwriteEngine::HandwriteEngine() = default;
HandwriteEngine::~HandwriteEngine() = default;

bool HandwriteEngine::load_model_from_file(const std::string& shw_path) {
    return model_.load_from_file(shw_path);
}

bool HandwriteEngine::load_model_from_memory(const uint8_t* data, size_t size) {
    return model_.load_from_memory(data, size);
}

bool HandwriteEngine::is_loaded() const { return model_.is_loaded(); }

void HandwriteEngine::set_beam_config(const BeamConfig& cfg) { beam_cfg_ = cfg; }

std::vector<HandwriteCandidate> HandwriteEngine::recognize(
    const StrokePoint* points,
    int num_points,
    int top_k) const {
    if (!model_.is_loaded() || !points || num_points <= 0) return {};

    std::vector<float> feats;
    const int n_frames = extract_features(points, num_points, feats);
    if (n_frames <= 0) return {};

    std::vector<float> log_probs;
    const int out_frames = model_.forward_log_probs(
        feats.data(), n_frames, log_probs, beam_cfg_.blank_gate_threshold);
    if (out_frames <= 0) return {};

    return decode_ctc_prefix_beam(
        log_probs.data(), out_frames, model_.num_classes(), model_.vocab(), beam_cfg_, top_k);
}

}  // namespace sumire::handwrite
