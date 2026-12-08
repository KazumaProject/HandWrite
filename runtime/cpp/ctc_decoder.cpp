#include "sumire_handwrite.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <unordered_map>

namespace sumire::handwrite {

namespace {

constexpr float kNegInf = -1e30f;
constexpr float kLmLogProbMin = -12.0f;
constexpr float kLmLogProbMax = 0.0f;

inline float dequantize_u8(uint8_t q) {
    return kLmLogProbMin + (static_cast<float>(q) / 255.0f) * (kLmLogProbMax - kLmLogProbMin);
}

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
    float lm = 0.0f;
};

}  // namespace

struct ShlmLanguageModel::Impl {
    bool loaded = false;
    uint32_t num_classes = 0;
    std::vector<float> unigram_lp;
    std::vector<uint32_t> bigram_keys;
    std::vector<uint8_t> bigram_vals;

    bool parse(const uint8_t* data, size_t size) {
        if (size < 20 || std::memcmp(data, "SHLM", 4) != 0) return false;
        uint32_t version = 0, n_cls = 0, n_bg = 0, reserved = 0;
        std::memcpy(&version, data + 4, 4);
        std::memcpy(&n_cls, data + 8, 4);
        std::memcpy(&n_bg, data + 12, 4);
        std::memcpy(&reserved, data + 16, 4);
        if (version != 1 || n_cls == 0) return false;

        const size_t need = 20ull + 4ull * n_cls + 5ull * n_bg;
        if (size < need) return false;

        size_t pos = 20;
        unigram_lp.resize(n_cls);
        std::memcpy(unigram_lp.data(), data + pos, 4ull * n_cls);
        pos += 4ull * n_cls;

        bigram_keys.resize(n_bg);
        if (n_bg > 0) {
            std::memcpy(bigram_keys.data(), data + pos, 4ull * n_bg);
            pos += 4ull * n_bg;
        }

        bigram_vals.resize(n_bg);
        if (n_bg > 0) {
            std::memcpy(bigram_vals.data(), data + pos, n_bg);
        }

        num_classes = n_cls;
        loaded = true;
        return true;
    }
};

ShlmLanguageModel::ShlmLanguageModel() : impl_(std::make_unique<Impl>()) {}
ShlmLanguageModel::~ShlmLanguageModel() = default;

bool ShlmLanguageModel::load_from_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    auto sz = f.tellg();
    if (sz <= 0) return false;
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) return false;
    return load_from_memory(buf.data(), buf.size());
}

bool ShlmLanguageModel::load_from_memory(const uint8_t* data, size_t size) {
    return impl_->parse(data, size);
}

bool ShlmLanguageModel::is_loaded() const { return impl_->loaded; }

float ShlmLanguageModel::score_bigram(uint16_t prev_id, uint16_t curr_id) const {
    if (!impl_->loaded || curr_id == 0 || curr_id >= impl_->num_classes) return 0.0f;
    const uint32_t key = (static_cast<uint32_t>(prev_id) << 16) | static_cast<uint32_t>(curr_id);
    auto it = std::lower_bound(impl_->bigram_keys.begin(), impl_->bigram_keys.end(), key);
    if (it != impl_->bigram_keys.end() && *it == key) {
        size_t idx = static_cast<size_t>(it - impl_->bigram_keys.begin());
        return dequantize_u8(impl_->bigram_vals[idx]);
    }
    return impl_->unigram_lp[curr_id] - 0.8f;
}

std::vector<HandwriteCandidate> decode_ctc_prefix_beam(
    const float* log_probs,
    int num_frames,
    int num_classes,
    const std::vector<std::string>& vocab,
    const BeamConfig& cfg,
    int top_k,
    const ShlmLanguageModel* lm) {
    if (!log_probs || num_frames <= 0 || num_classes <= 1) return {};

    const bool use_lm = (lm != nullptr && lm->is_loaded() && cfg.lm_weight > 0.0f);

    using BeamMap = std::unordered_map<std::vector<uint16_t>, BeamVal, PrefixHash>;
    BeamMap beams;
    beams.reserve(static_cast<size_t>(cfg.beam_width) * 4);
    beams[{}] = BeamVal{0.0f, kNegInf, 0.0f};

    auto add_hyp = [](BeamMap& tbl, std::vector<uint16_t>&& pref, float pb, float pnb, float lm_s) {
        auto it = tbl.find(pref);
        if (it == tbl.end()) {
            tbl.emplace(std::move(pref), BeamVal{pb, pnb, lm_s});
        } else {
            it->second.pb = logsumexp2(it->second.pb, pb);
            it->second.pnb = logsumexp2(it->second.pnb, pnb);
            if (lm_s > it->second.lm) it->second.lm = lm_s;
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
                add_hyp(next_beams, std::move(npref), logsumexp2(v.pb, v.pnb) + p_blank_t, kNegInf, v.lm);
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
            add_hyp(next_beams, std::vector<uint16_t>(pref), p_tot + p_blank_t, kNegInf, v.lm);

            const uint16_t last_c = pref.empty() ? 0 : pref.back();
            for (const auto& [cid, lp_c] : top_chars) {
                const uint16_t cid16 = static_cast<uint16_t>(cid);
                float d_lm = 0.0f;
                if (use_lm) {
                    const float w = pref.empty() ? (cfg.lm_weight * cfg.first_char_lm_scale) : cfg.lm_weight;
                    d_lm = w * lm->score_bigram(last_c, cid16);
                }

                if (cid16 == last_c) {
                    if (v.pnb > kNegInf * 0.5f) {
                        add_hyp(next_beams, std::vector<uint16_t>(pref), kNegInf, v.pnb + lp_c, v.lm);
                    }
                    if (v.pb > kNegInf * 0.5f) {
                        std::vector<uint16_t> ext = pref;
                        ext.push_back(cid16);
                        add_hyp(next_beams, std::move(ext), kNegInf, v.pb + lp_c, v.lm + d_lm);
                    }
                } else {
                    std::vector<uint16_t> ext = pref;
                    ext.push_back(cid16);
                    add_hyp(next_beams, std::move(ext), kNegInf, p_tot + lp_c, v.lm + d_lm);
                }
            }
        }

        if (static_cast<int>(next_beams.size()) > cfg.beam_width) {
            std::vector<std::pair<float, BeamMap::iterator>> ranked;
            ranked.reserve(next_beams.size());
            for (auto it = next_beams.begin(); it != next_beams.end(); ++it) {
                ranked.emplace_back(logsumexp2(it->second.pb, it->second.pnb) + it->second.lm, it);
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
            out.push_back(HandwriteCandidate{std::move(text), logsumexp2(v.pb, v.pnb) + v.lm});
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

bool HandwriteEngine::load_lm_from_file(const std::string& shlm_path) {
    return lm_.load_from_file(shlm_path);
}

bool HandwriteEngine::load_lm_from_memory(const uint8_t* data, size_t size) {
    return lm_.load_from_memory(data, size);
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
        log_probs.data(), out_frames, model_.num_classes(), model_.vocab(),
        beam_cfg_, top_k, lm_.is_loaded() ? &lm_ : nullptr);
}

}  // namespace sumire::handwrite
