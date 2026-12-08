// Minimal C ABI wrapper so Python (ctypes) / Web demo / FFI can invoke the C++17 NEON engine directly.
#include "sumire_handwrite.hpp"

#include <cstring>
#include <string>
#include <vector>

using namespace sumire::handwrite;

extern "C" {

#if defined(_WIN32)
#define SHW_API __declspec(dllexport)
#else
#define SHW_API __attribute__((visibility("default")))
#endif

SHW_API void* shw_engine_create(const char* shw_path) {
    if (!shw_path) return nullptr;
    auto* engine = new HandwriteEngine();
    if (!engine->load_model_from_file(shw_path)) {
        delete engine;
        return nullptr;
    }
    return engine;
}

SHW_API int shw_engine_load_lm(void* handle, const char* shlm_path) {
    auto* engine = reinterpret_cast<HandwriteEngine*>(handle);
    if (!engine || !shlm_path) return 0;
    return engine->load_lm_from_file(shlm_path) ? 1 : 0;
}

SHW_API void shw_engine_destroy(void* handle) {
    delete reinterpret_cast<HandwriteEngine*>(handle);
}

// packed_points: [x0, y0, stroke_id0, x1, y1, stroke_id1, ...]
// Writes newline-separated "text\tscore" UTF-8 into out_buf (null-terminated).
// Returns bytes written (excluding NUL), or -1 on error.
SHW_API int shw_engine_recognize(
    void* handle,
    const float* packed_points,
    int num_points,
    int top_k,
    char* out_buf,
    int out_buf_size) {
    auto* engine = reinterpret_cast<HandwriteEngine*>(handle);
    if (!engine || !packed_points || num_points <= 0 || !out_buf || out_buf_size <= 1) {
        return -1;
    }
    std::vector<StrokePoint> pts(static_cast<size_t>(num_points));
    for (int i = 0; i < num_points; ++i) {
        pts[i].x = packed_points[i * 3 + 0];
        pts[i].y = packed_points[i * 3 + 1];
        pts[i].stroke_id = static_cast<int32_t>(packed_points[i * 3 + 2]);
    }
    auto cands = engine->recognize(pts.data(), num_points, top_k);
    std::string joined;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (i > 0) joined.push_back('\n');
        joined += cands[i].text;
        joined.push_back('\t');
        joined += std::to_string(cands[i].score);
    }
    int n = static_cast<int>(std::min(joined.size(), static_cast<size_t>(out_buf_size - 1)));
    std::memcpy(out_buf, joined.data(), static_cast<size_t>(n));
    out_buf[n] = '\0';
    return n;
}

}  // extern "C"
