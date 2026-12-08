#include "sumire_handwrite.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <unordered_map>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define SHW_USE_NEON 1
#else
#define SHW_USE_NEON 0
#endif

namespace sumire::handwrite {

namespace {

constexpr uint8_t kDtypeFp32 = 0;
constexpr uint8_t kDtypeInt8PerCh = 1;

struct RawTensor {
    uint8_t dtype = kDtypeFp32;
    std::vector<uint32_t> shape;
    std::vector<float> f32;
    std::vector<int8_t> i8;
    std::vector<float> scales;

    std::vector<float> to_fp32() const {
        if (dtype == kDtypeFp32) return f32;
        std::vector<float> out(i8.size());
        const size_t n_sc = scales.size();
        const size_t inner = (n_sc > 0) ? (i8.size() / n_sc) : i8.size();
        for (size_t ch = 0; ch < n_sc; ++ch) {
            const float sc = scales[ch];
            const size_t off = ch * inner;
            for (size_t j = 0; j < inner; ++j) {
                out[off + j] = static_cast<float>(i8[off + j]) * sc;
            }
        }
        return out;
    }
};

inline float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float siluf_fast(float x) {
    return x * sigmoidf_fast(x);
}

inline float dot_f32(const float* a, const float* b, int n) {
#if SHW_USE_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vmlaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vmlaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    acc0 = vaddq_f32(acc0, acc1);
    for (; i + 4 <= n; i += 4) {
        acc0 = vmlaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
#if defined(__aarch64__)
    float sum = vaddvq_f32(acc0);
#else
    float32x2_t sum2 = vadd_f32(vget_low_f32(acc0), vget_high_f32(acc0));
    sum2 = vpadd_f32(sum2, sum2);
    float sum = vget_lane_f32(sum2, 0);
#endif
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

// Memory-compact FP32 x INT8 dot product (keeps 3,356-class head weights quantized in RAM)
inline float dot_f32_i8(const float* a, const int8_t* b_i8, int n) {
#if SHW_USE_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        int8x8_t q8 = vld1_s8(b_i8 + i);
        int16x8_t q16 = vmovl_s8(q8);
        float32x4_t bf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
        float32x4_t bf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
        acc0 = vmlaq_f32(acc0, vld1q_f32(a + i), bf0);
        acc1 = vmlaq_f32(acc1, vld1q_f32(a + i + 4), bf1);
    }
    acc0 = vaddq_f32(acc0, acc1);
#if defined(__aarch64__)
    float sum = vaddvq_f32(acc0);
#else
    float32x2_t sum2 = vadd_f32(vget_low_f32(acc0), vget_high_f32(acc0));
    sum2 = vpadd_f32(sum2, sum2);
    float sum = vget_lane_f32(sum2, 0);
#endif
    for (; i < n; ++i) sum += a[i] * static_cast<float>(b_i8[i]);
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += a[i] * static_cast<float>(b_i8[i]);
    return sum;
#endif
}

void layer_norm_inplace(
    float* x,
    int t_len,
    int c,
    const float* gamma,
    const float* beta,
    float eps = 1e-5f) {
    for (int t = 0; t < t_len; ++t) {
        float* row = x + t * c;
        float mean = 0.0f;
        for (int i = 0; i < c; ++i) mean += row[i];
        mean /= static_cast<float>(c);

        float var = 0.0f;
        for (int i = 0; i < c; ++i) {
            float d = row[i] - mean;
            var += d * d;
        }
        const float inv_std = 1.0f / std::sqrt(var / static_cast<float>(c) + eps);
        for (int i = 0; i < c; ++i) {
            row[i] = (row[i] - mean) * inv_std * gamma[i] + beta[i];
        }
    }
}

void conv1d_strided(
    const float* in,
    float* out,
    int t_in,
    int t_out,
    int c_in,
    int c_out,
    int kernel_size,
    int stride,
    int padding,
    const float* weight,  // [C_out, C_in, K]
    const float* bias) {
    for (int t = 0; t < t_out; ++t) {
        float* dst = out + t * c_out;
        const int base_t = t * stride - padding;
        for (int oc = 0; oc < c_out; ++oc) {
            float sum = bias ? bias[oc] : 0.0f;
            const float* w_oc = weight + static_cast<size_t>(oc) * c_in * kernel_size;
            for (int k = 0; k < kernel_size; ++k) {
                const int src_t = base_t + k;
                if (src_t < 0 || src_t >= t_in) continue;
                const float* x_t = in + src_t * c_in;
                for (int ic = 0; ic < c_in; ++ic) {
                    sum += x_t[ic] * w_oc[ic * kernel_size + k];
                }
            }
            dst[oc] = sum;
        }
    }
}

void depthwise_conv1d(
    const float* in,
    float* out,
    int t_len,
    int c,
    int kernel_size,
    int dilation,
    const float* weight,  // [C, K]
    const float* bias) {
    const int pad = (kernel_size - 1) * dilation / 2;
    for (int t = 0; t < t_len; ++t) {
        float* dst = out + t * c;
        for (int ch = 0; ch < c; ++ch) {
            float sum = bias ? bias[ch] : 0.0f;
            const float* w_ch = weight + ch * kernel_size;
            for (int k = 0; k < kernel_size; ++k) {
                const int src_t = t + k * dilation - pad;
                if (src_t >= 0 && src_t < t_len) {
                    sum += in[src_t * c + ch] * w_ch[k];
                }
            }
            dst[ch] = sum;
        }
    }
}

void linear_frames(
    const float* in,
    float* out,
    int t_len,
    int c_in,
    int c_out,
    const float* weight,  // [C_out, C_in]
    const float* bias) {
    for (int t = 0; t < t_len; ++t) {
        const float* x_t = in + t * c_in;
        float* y_t = out + t * c_out;
        for (int oc = 0; oc < c_out; ++oc) {
            const float* w_row = weight + static_cast<size_t>(oc) * c_in;
            y_t[oc] = dot_f32(x_t, w_row, c_in) + (bias ? bias[oc] : 0.0f);
        }
    }
}

struct TcnBlockWeights {
    std::vector<float> norm_w, norm_b;
    std::vector<float> dw_w, dw_b;
    std::vector<float> pw_in_w, pw_in_b;
    std::vector<float> pw_out_w, pw_out_b;
    int dilation = 1;
};

struct GruDirWeights {
    std::vector<float> w_ih, w_hh;  // [3*H, in_dim], [3*H, H]
    std::vector<float> b_ih, b_hh;  // [3*H]
};

struct BiGruLayerWeights {
    int in_dim = 0;
    GruDirWeights fwd;
    GruDirWeights bwd;
};

struct MhsaBlockWeights {
    std::vector<float> norm1_w, norm1_b;
    std::vector<float> in_proj_w, in_proj_b;   // [3*D, D], [3*D]
    std::vector<float> out_proj_w, out_proj_b; // [D, D], [D]
    std::vector<float> norm2_w, norm2_b;
    std::vector<float> ffn_in_w, ffn_in_b;     // [4*D, D], [4*D]
    std::vector<float> ffn_out_w, ffn_out_b;   // [D, 2*D], [D]
};

void run_gru_dir(
    const float* in,   // [T, in_dim]
    float* out,        // [T, 2*H], writes at offset out_offset..out_offset+H
    int t_len,
    int in_dim,
    int h_dim,
    int out_offset,
    bool reverse,
    const GruDirWeights& w,
    std::vector<float>& h_state,
    std::vector<float>& gi,
    std::vector<float>& gh) {
    h_state.assign(h_dim, 0.0f);
    gi.resize(3 * h_dim);
    gh.resize(3 * h_dim);

    const float* w_ih = w.w_ih.data();
    const float* w_hh = w.w_hh.data();
    const float* b_ih = w.b_ih.data();
    const float* b_hh = w.b_hh.data();

    for (int step = 0; step < t_len; ++step) {
        const int t = reverse ? (t_len - 1 - step) : step;
        const float* x_t = in + t * in_dim;

        for (int g = 0; g < 3 * h_dim; ++g) {
            gi[g] = dot_f32(x_t, w_ih + static_cast<size_t>(g) * in_dim, in_dim) + b_ih[g];
            gh[g] = dot_f32(h_state.data(), w_hh + static_cast<size_t>(g) * h_dim, h_dim) + b_hh[g];
        }

        float* dst = out + t * (2 * h_dim) + out_offset;
        for (int j = 0; j < h_dim; ++j) {
            const float r = sigmoidf_fast(gi[j] + gh[j]);
            const float z = sigmoidf_fast(gi[h_dim + j] + gh[h_dim + j]);
            const float n = std::tanh(gi[2 * h_dim + j] + r * gh[2 * h_dim + j]);
            const float h_new = (1.0f - z) * n + z * h_state[j];
            h_state[j] = h_new;
            dst[j] = h_new;
        }
    }
}

}  // namespace

struct ShwModel::Impl {
    bool loaded = false;
    int input_dim = kFeatureDim;
    int hidden_dim = 192;
    int tcn_layers = 4;
    int tcn_kernel_size = 5;
    int backbone_type = 0;  // 0 = tcn_bigru, 1 = tcn_mhsa
    int global_layers = 2;
    int num_heads = 4;
    int num_classes = 0;
    std::vector<std::string> vocab;

    std::vector<float> stem_w, stem_b;
    std::vector<float> stem_norm_w, stem_norm_b;
    std::vector<TcnBlockWeights> tcn_blocks;

    // Backbone 0: BiGRU
    std::vector<BiGruLayerWeights> gru_layers;
    std::vector<float> gru_proj_w, gru_proj_b;

    // Backbone 1: MHSA + SwiGLU
    std::vector<MhsaBlockWeights> mhsa_blocks;

    std::vector<float> final_norm_w, final_norm_b;
    std::vector<float> blank_gate_w, blank_gate_b;

    // INT8-packed classifier head (kept quantized in RAM!)
    bool cls_is_int8 = false;
    std::vector<int8_t> cls_w_i8;
    std::vector<float> cls_scales;
    std::vector<float> cls_w_f32;
    std::vector<float> cls_b;

    // Reusable scratch buffers
    mutable std::vector<float> buf_h;
    mutable std::vector<float> buf_tmp1;
    mutable std::vector<float> buf_tmp2;
    mutable std::vector<float> buf_glu;
    mutable std::vector<float> buf_gru_a;
    mutable std::vector<float> buf_gru_b;
    mutable std::vector<float> buf_h_state;
    mutable std::vector<float> buf_gi;
    mutable std::vector<float> buf_gh;
    mutable std::vector<float> buf_qkv;
    mutable std::vector<float> buf_attn;
    mutable std::vector<float> buf_scores;
    mutable std::vector<float> buf_logits;

    bool parse(const uint8_t* data, size_t size) {
        if (size < 48) return false;
        if (std::memcmp(data, "SHW1", 4) != 0) return false;

        size_t pos = 4;
        auto read_u32 = [&](uint32_t& v) -> bool {
            if (pos + 4 > size) return false;
            std::memcpy(&v, data + pos, 4);
            pos += 4;
            return true;
        };

        uint32_t ver = 0, in_d = 0, hid_d = 0, n_tcn = 0, k_sz = 0;
        uint32_t bb = 0, n_glob = 0, n_heads = 0, n_cls = 0, n_tens = 0, vocab_bytes = 0;
        if (!read_u32(ver) || !read_u32(in_d) || !read_u32(hid_d) || !read_u32(n_tcn) ||
            !read_u32(k_sz) || !read_u32(bb) || !read_u32(n_glob) || !read_u32(n_heads) ||
            !read_u32(n_cls) || !read_u32(n_tens) || !read_u32(vocab_bytes)) {
            return false;
        }
        if (ver != 1 || n_cls == 0) return false;

        input_dim = static_cast<int>(in_d);
        hidden_dim = static_cast<int>(hid_d);
        tcn_layers = static_cast<int>(n_tcn);
        tcn_kernel_size = static_cast<int>(k_sz);
        backbone_type = static_cast<int>(bb);
        global_layers = static_cast<int>(n_glob);
        num_heads = static_cast<int>(n_heads);
        num_classes = static_cast<int>(n_cls);

        std::vector<uint32_t> dilations(n_tcn);
        for (uint32_t i = 0; i < n_tcn; ++i) {
            if (!read_u32(dilations[i])) return false;
        }

        // Parse embedded NUL-separated UTF-8 vocabulary table
        if (pos + vocab_bytes > size) return false;
        vocab.clear();
        vocab.reserve(n_cls);
        const char* vptr = reinterpret_cast<const char*>(data + pos);
        size_t vstart = 0;
        for (size_t i = 0; i < vocab_bytes; ++i) {
            if (vptr[i] == '\0') {
                vocab.emplace_back(vptr + vstart, i - vstart);
                vstart = i + 1;
            }
        }
        if (vstart <= vocab_bytes) {
            vocab.emplace_back(vptr + vstart, vocab_bytes - vstart);
        }
        pos += vocab_bytes;
        if (static_cast<int>(vocab.size()) != num_classes) return false;

        // Parse tensors
        std::unordered_map<std::string, RawTensor> tensors;
        for (uint32_t t = 0; t < n_tens; ++t) {
            if (pos + 4 > size) return false;
            uint16_t name_len = 0;
            std::memcpy(&name_len, data + pos, 2);
            pos += 2;
            uint8_t dtype = data[pos++];
            uint8_t ndim = data[pos++];
            if (pos + name_len + 4u * ndim > size) return false;

            std::string name(reinterpret_cast<const char*>(data + pos), name_len);
            pos += name_len;

            RawTensor rt;
            rt.dtype = dtype;
            rt.shape.resize(ndim);
            size_t numel = 1;
            for (uint8_t d = 0; d < ndim; ++d) {
                uint32_t s = 0;
                std::memcpy(&s, data + pos, 4);
                pos += 4;
                rt.shape[d] = s;
                numel *= s;
            }

            if (dtype == kDtypeInt8PerCh) {
                uint32_t sc_len = 0;
                if (!read_u32(sc_len)) return false;
                if (pos + 4ull * sc_len + numel > size) return false;
                rt.scales.resize(sc_len);
                std::memcpy(rt.scales.data(), data + pos, 4ull * sc_len);
                pos += 4ull * sc_len;
                rt.i8.resize(numel);
                std::memcpy(rt.i8.data(), data + pos, numel);
                pos += numel;
            } else if (dtype == kDtypeFp32) {
                if (pos + 4ull * numel > size) return false;
                rt.f32.resize(numel);
                std::memcpy(rt.f32.data(), data + pos, 4ull * numel);
                pos += 4ull * numel;
            } else {
                return false;
            }
            tensors.emplace(std::move(name), std::move(rt));
        }

        auto grab_f32 = [&](const std::string& key, std::vector<float>& dst) -> bool {
            auto it = tensors.find(key);
            if (it == tensors.end()) return false;
            dst = it->second.to_fp32();
            return true;
        };

        if (!grab_f32("stem_conv.weight", stem_w) || !grab_f32("stem_conv.bias", stem_b) ||
            !grab_f32("stem_norm.weight", stem_norm_w) || !grab_f32("stem_norm.bias", stem_norm_b) ||
            !grab_f32("final_norm.weight", final_norm_w) || !grab_f32("final_norm.bias", final_norm_b) ||
            !grab_f32("blank_gate.weight", blank_gate_w) || !grab_f32("blank_gate.bias", blank_gate_b) ||
            !grab_f32("classifier.bias", cls_b)) {
            return false;
        }

        // Keep classifier.weight packed in INT8 if quantized!
        auto cls_it = tensors.find("classifier.weight");
        if (cls_it == tensors.end()) return false;
        if (cls_it->second.dtype == kDtypeInt8PerCh) {
            cls_is_int8 = true;
            cls_w_i8 = std::move(cls_it->second.i8);
            cls_scales = std::move(cls_it->second.scales);
        } else {
            cls_is_int8 = false;
            cls_w_f32 = std::move(cls_it->second.f32);
        }

        tcn_blocks.resize(tcn_layers);
        for (int i = 0; i < tcn_layers; ++i) {
            std::string pfx = "tcn_blocks." + std::to_string(i) + ".";
            tcn_blocks[i].dilation = static_cast<int>(dilations[i]);
            if (!grab_f32(pfx + "norm.weight", tcn_blocks[i].norm_w) ||
                !grab_f32(pfx + "norm.bias", tcn_blocks[i].norm_b) ||
                !grab_f32(pfx + "dw_conv.weight", tcn_blocks[i].dw_w) ||
                !grab_f32(pfx + "dw_conv.bias", tcn_blocks[i].dw_b) ||
                !grab_f32(pfx + "pw_in.weight", tcn_blocks[i].pw_in_w) ||
                !grab_f32(pfx + "pw_in.bias", tcn_blocks[i].pw_in_b) ||
                !grab_f32(pfx + "pw_out.weight", tcn_blocks[i].pw_out_w) ||
                !grab_f32(pfx + "pw_out.bias", tcn_blocks[i].pw_out_b)) {
                return false;
            }
        }

        if (backbone_type == 0) {
            gru_layers.resize(global_layers);
            for (int l = 0; l < global_layers; ++l) {
                std::string ls = std::to_string(l);
                gru_layers[l].in_dim = (l == 0) ? hidden_dim : (hidden_dim * 2);
                if (!grab_f32("gru.weight_ih_l" + ls, gru_layers[l].fwd.w_ih) ||
                    !grab_f32("gru.weight_hh_l" + ls, gru_layers[l].fwd.w_hh) ||
                    !grab_f32("gru.bias_ih_l" + ls, gru_layers[l].fwd.b_ih) ||
                    !grab_f32("gru.bias_hh_l" + ls, gru_layers[l].fwd.b_hh) ||
                    !grab_f32("gru.weight_ih_l" + ls + "_reverse", gru_layers[l].bwd.w_ih) ||
                    !grab_f32("gru.weight_hh_l" + ls + "_reverse", gru_layers[l].bwd.w_hh) ||
                    !grab_f32("gru.bias_ih_l" + ls + "_reverse", gru_layers[l].bwd.b_ih) ||
                    !grab_f32("gru.bias_hh_l" + ls + "_reverse", gru_layers[l].bwd.b_hh)) {
                    return false;
                }
            }
            if (!grab_f32("gru_proj.weight", gru_proj_w) || !grab_f32("gru_proj.bias", gru_proj_b)) {
                return false;
            }
        } else if (backbone_type == 1) {
            mhsa_blocks.resize(global_layers);
            for (int l = 0; l < global_layers; ++l) {
                std::string pfx = "mhsa_blocks." + std::to_string(l) + ".";
                if (!grab_f32(pfx + "norm1.weight", mhsa_blocks[l].norm1_w) ||
                    !grab_f32(pfx + "norm1.bias", mhsa_blocks[l].norm1_b) ||
                    !grab_f32(pfx + "attn.in_proj_weight", mhsa_blocks[l].in_proj_w) ||
                    !grab_f32(pfx + "attn.in_proj_bias", mhsa_blocks[l].in_proj_b) ||
                    !grab_f32(pfx + "attn.out_proj.weight", mhsa_blocks[l].out_proj_w) ||
                    !grab_f32(pfx + "attn.out_proj.bias", mhsa_blocks[l].out_proj_b) ||
                    !grab_f32(pfx + "norm2.weight", mhsa_blocks[l].norm2_w) ||
                    !grab_f32(pfx + "norm2.bias", mhsa_blocks[l].norm2_b) ||
                    !grab_f32(pfx + "ffn_in.weight", mhsa_blocks[l].ffn_in_w) ||
                    !grab_f32(pfx + "ffn_in.bias", mhsa_blocks[l].ffn_in_b) ||
                    !grab_f32(pfx + "ffn_out.weight", mhsa_blocks[l].ffn_out_w) ||
                    !grab_f32(pfx + "ffn_out.bias", mhsa_blocks[l].ffn_out_b)) {
                    return false;
                }
            }
        } else {
            return false;
        }

        loaded = true;
        return true;
    }
};

ShwModel::ShwModel() : impl_(std::make_unique<Impl>()) {}
ShwModel::~ShwModel() = default;

bool ShwModel::load_from_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    auto sz = f.tellg();
    if (sz <= 0) return false;
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) return false;
    return load_from_memory(buf.data(), buf.size());
}

bool ShwModel::load_from_memory(const uint8_t* data, size_t size) {
    return impl_->parse(data, size);
}

bool ShwModel::is_loaded() const { return impl_->loaded; }
int ShwModel::num_classes() const { return impl_->num_classes; }
int ShwModel::hidden_dim() const { return impl_->hidden_dim; }
int ShwModel::backbone_type() const { return impl_->backbone_type; }
const std::vector<std::string>& ShwModel::vocab() const { return impl_->vocab; }

int ShwModel::forward_log_probs(
    const float* feats,
    int num_frames,
    std::vector<float>& out_log_probs,
    float blank_gate_threshold,
    int* out_skipped_frames) const {
    if (!impl_->loaded || !feats || num_frames <= 0) return 0;

    const int c = impl_->hidden_dim;
    const int t_out = std::max(1, (num_frames + 1) / 2);
    const size_t tc = static_cast<size_t>(t_out) * c;

    impl_->buf_h.resize(tc);
    impl_->buf_tmp1.resize(tc);
    impl_->buf_tmp2.resize(tc);
    impl_->buf_glu.resize(tc * 2);

    // 1. Stride-2 Stem Conv1d(10 -> C, k=5, pad=2) + LayerNorm + SiLU
    conv1d_strided(
        feats, impl_->buf_h.data(), num_frames, t_out, impl_->input_dim, c,
        impl_->tcn_kernel_size, 2, 2, impl_->stem_w.data(), impl_->stem_b.data());
    layer_norm_inplace(
        impl_->buf_h.data(), t_out, c, impl_->stem_norm_w.data(), impl_->stem_norm_b.data());
    for (size_t i = 0; i < tc; ++i) {
        impl_->buf_h[i] = siluf_fast(impl_->buf_h[i]);
    }

    // 2. Dilated Depthwise-Separable SwiGLU TCN Blocks
    for (const auto& blk : impl_->tcn_blocks) {
        std::memcpy(impl_->buf_tmp1.data(), impl_->buf_h.data(), sizeof(float) * tc);
        layer_norm_inplace(impl_->buf_tmp1.data(), t_out, c, blk.norm_w.data(), blk.norm_b.data());

        depthwise_conv1d(
            impl_->buf_tmp1.data(), impl_->buf_tmp2.data(), t_out, c,
            impl_->tcn_kernel_size, blk.dilation, blk.dw_w.data(), blk.dw_b.data());

        linear_frames(
            impl_->buf_tmp2.data(), impl_->buf_glu.data(), t_out, c, c * 2,
            blk.pw_in_w.data(), blk.pw_in_b.data());

        for (int t = 0; t < t_out; ++t) {
            const float* g = impl_->buf_glu.data() + t * (2 * c);
            float* dst = impl_->buf_tmp1.data() + t * c;
            for (int i = 0; i < c; ++i) {
                dst[i] = siluf_fast(g[i]) * sigmoidf_fast(g[c + i]);
            }
        }

        linear_frames(
            impl_->buf_tmp1.data(), impl_->buf_tmp2.data(), t_out, c, c,
            blk.pw_out_w.data(), blk.pw_out_b.data());

        for (size_t i = 0; i < tc; ++i) {
            impl_->buf_h[i] += impl_->buf_tmp2[i];
        }
    }

    // 3. Global Bidirectional Context Encoder
    if (impl_->backbone_type == 0) {
        impl_->buf_gru_a.resize(tc * 2);
        impl_->buf_gru_b.resize(tc * 2);

        const float* layer_in = impl_->buf_h.data();
        float* layer_out = impl_->buf_gru_a.data();
        for (int l = 0; l < impl_->global_layers; ++l) {
            const auto& gw = impl_->gru_layers[l];
            run_gru_dir(layer_in, layer_out, t_out, gw.in_dim, c, 0, false, gw.fwd,
                        impl_->buf_h_state, impl_->buf_gi, impl_->buf_gh);
            run_gru_dir(layer_in, layer_out, t_out, gw.in_dim, c, c, true, gw.bwd,
                        impl_->buf_h_state, impl_->buf_gi, impl_->buf_gh);
            layer_in = layer_out;
            layer_out = (layer_out == impl_->buf_gru_a.data())
                ? impl_->buf_gru_b.data()
                : impl_->buf_gru_a.data();
        }
        linear_frames(
            layer_in, impl_->buf_tmp1.data(), t_out, c * 2, c,
            impl_->gru_proj_w.data(), impl_->gru_proj_b.data());
        for (size_t i = 0; i < tc; ++i) {
            impl_->buf_h[i] += impl_->buf_tmp1[i];
        }
    } else {
        const int n_heads = impl_->num_heads;
        const int head_dim = c / n_heads;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        impl_->buf_qkv.resize(tc * 3);
        impl_->buf_attn.resize(tc);
        impl_->buf_scores.resize(t_out);
        impl_->buf_glu.resize(tc * 4);

        for (const auto& blk : impl_->mhsa_blocks) {
            std::memcpy(impl_->buf_tmp1.data(), impl_->buf_h.data(), sizeof(float) * tc);
            layer_norm_inplace(impl_->buf_tmp1.data(), t_out, c, blk.norm1_w.data(), blk.norm1_b.data());

            // QKV projection: [T', C] -> [T', 3*C]
            linear_frames(
                impl_->buf_tmp1.data(), impl_->buf_qkv.data(), t_out, c, 3 * c,
                blk.in_proj_w.data(), blk.in_proj_b.data());

            std::fill(impl_->buf_attn.begin(), impl_->buf_attn.end(), 0.0f);
            for (int hd = 0; hd < n_heads; ++hd) {
                const int off = hd * head_dim;
                for (int t = 0; t < t_out; ++t) {
                    const float* q_t = impl_->buf_qkv.data() + t * (3 * c) + off;
                    float max_s = -1e30f;
                    for (int s = 0; s < t_out; ++s) {
                        const float* k_s = impl_->buf_qkv.data() + s * (3 * c) + c + off;
                        float sc = dot_f32(q_t, k_s, head_dim) * attn_scale;
                        impl_->buf_scores[s] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    float sum_e = 0.0f;
                    for (int s = 0; s < t_out; ++s) {
                        float e = std::exp(impl_->buf_scores[s] - max_s);
                        impl_->buf_scores[s] = e;
                        sum_e += e;
                    }
                    const float inv_e = 1.0f / sum_e;
                    float* out_t = impl_->buf_attn.data() + t * c + off;
                    for (int s = 0; s < t_out; ++s) {
                        const float w = impl_->buf_scores[s] * inv_e;
                        const float* v_s = impl_->buf_qkv.data() + s * (3 * c) + 2 * c + off;
                        for (int d = 0; d < head_dim; ++d) {
                            out_t[d] += w * v_s[d];
                        }
                    }
                }
            }

            linear_frames(
                impl_->buf_attn.data(), impl_->buf_tmp2.data(), t_out, c, c,
                blk.out_proj_w.data(), blk.out_proj_b.data());
            for (size_t i = 0; i < tc; ++i) impl_->buf_h[i] += impl_->buf_tmp2[i];

            // Pre-norm SwiGLU FFN
            std::memcpy(impl_->buf_tmp1.data(), impl_->buf_h.data(), sizeof(float) * tc);
            layer_norm_inplace(impl_->buf_tmp1.data(), t_out, c, blk.norm2_w.data(), blk.norm2_b.data());
            linear_frames(
                impl_->buf_tmp1.data(), impl_->buf_glu.data(), t_out, c, c * 4,
                blk.ffn_in_w.data(), blk.ffn_in_b.data());

            impl_->buf_gru_a.resize(tc * 2);
            for (int t = 0; t < t_out; ++t) {
                const float* g = impl_->buf_glu.data() + t * (4 * c);
                float* dst = impl_->buf_gru_a.data() + t * (2 * c);
                for (int i = 0; i < 2 * c; ++i) {
                    dst[i] = siluf_fast(g[i]) * sigmoidf_fast(g[2 * c + i]);
                }
            }
            linear_frames(
                impl_->buf_gru_a.data(), impl_->buf_tmp2.data(), t_out, c * 2, c,
                blk.ffn_out_w.data(), blk.ffn_out_b.data());
            for (size_t i = 0; i < tc; ++i) impl_->buf_h[i] += impl_->buf_tmp2[i];
        }
    }

    // 4. Final LayerNorm + Blank-Gate Early-Skip + INT8 Classifier Head
    layer_norm_inplace(
        impl_->buf_h.data(), t_out, c, impl_->final_norm_w.data(), impl_->final_norm_b.data());

    const int V = impl_->num_classes;
    out_log_probs.resize(static_cast<size_t>(t_out) * V);
    impl_->buf_logits.resize(V);
    int skipped = 0;

    for (int t = 0; t < t_out; ++t) {
        const float* h_t = impl_->buf_h.data() + t * c;
        float* dst = out_log_probs.data() + static_cast<size_t>(t) * V;

        // Check 1-unit Blank-Gate before executing the V-row classifier GEMV
        if (blank_gate_threshold < 1.0f) {
            const float bg_logit = dot_f32(h_t, impl_->blank_gate_w.data(), c) + impl_->blank_gate_b[0];
            if (sigmoidf_fast(bg_logit) > blank_gate_threshold) {
                dst[0] = 0.0f;
                std::fill(dst + 1, dst + V, -30.0f);
                ++skipped;
                continue;
            }
        }

        float max_l = -1e30f;
        if (impl_->cls_is_int8) {
            for (int v = 0; v < V; ++v) {
                const int8_t* w_row = impl_->cls_w_i8.data() + static_cast<size_t>(v) * c;
                const float val = dot_f32_i8(h_t, w_row, c) * impl_->cls_scales[v] + impl_->cls_b[v];
                impl_->buf_logits[v] = val;
                if (val > max_l) max_l = val;
            }
        } else {
            for (int v = 0; v < V; ++v) {
                const float* w_row = impl_->cls_w_f32.data() + static_cast<size_t>(v) * c;
                const float val = dot_f32(h_t, w_row, c) + impl_->cls_b[v];
                impl_->buf_logits[v] = val;
                if (val > max_l) max_l = val;
            }
        }

        float sum_exp = 0.0f;
        for (int v = 0; v < V; ++v) {
            sum_exp += std::exp(impl_->buf_logits[v] - max_l);
        }
        const float log_z = max_l + std::log(sum_exp);
        for (int v = 0; v < V; ++v) {
            dst[v] = impl_->buf_logits[v] - log_z;
        }
    }

    if (out_skipped_frames) *out_skipped_frames = skipped;
    return t_out;
}

}  // namespace sumire::handwrite
