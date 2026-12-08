#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sumire::handwrite {

constexpr int kFeatureDim = 10;
constexpr int kMaxSequenceFrames = 512;
constexpr float kDefaultResampleStep = 0.06f;

struct StrokePoint {
    float x = 0.0f;
    float y = 0.0f;
    int32_t stroke_id = 0;
};

struct HandwriteCandidate {
    std::string text;
    float score = 0.0f;
};

struct BeamConfig {
    int beam_width = 12;
    int top_chars_per_frame = 8;
    float blank_skip_threshold = -0.005f;
    float blank_gate_threshold = 0.995f;
    float lm_weight = 0.22f;          // Applied to 2nd+ char bigram transitions
    float first_char_lm_scale = 0.05f; // Nearly zero on 1st char to never suppress rare single kanji
};

// Bit-for-bit equivalent of training/features.py::extract_features.
// Returns number of extracted frames T (writes T * kFeatureDim floats into out_feats).
int extract_features(
    const StrokePoint* points,
    int num_points,
    std::vector<float>& out_feats,
    float resample_step = kDefaultResampleStep,
    int max_frames = kMaxSequenceFrames);

class ShwModel {
public:
    ShwModel();
    ~ShwModel();

    ShwModel(const ShwModel&) = delete;
    ShwModel& operator=(const ShwModel&) = delete;

    bool load_from_file(const std::string& path);
    bool load_from_memory(const uint8_t* data, size_t size);

    bool is_loaded() const;
    int num_classes() const;
    int hidden_dim() const;
    int backbone_type() const;  // 0 = tcn_bigru, 1 = tcn_mhsa
    const std::vector<std::string>& vocab() const;

    // Runs forward pass on feats [num_frames, kFeatureDim].
    // Writes [out_frames, num_classes] log probabilities into out_log_probs.
    // Frames skipped by Blank-Gate have log_probs[0] = 0.0 and others = -30.0.
    // Returns number of output frames T' (0 on error).
    int forward_log_probs(
        const float* feats,
        int num_frames,
        std::vector<float>& out_log_probs,
        float blank_gate_threshold = 0.995f,
        int* out_skipped_frames = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class ShlmLanguageModel {
public:
    ShlmLanguageModel();
    ~ShlmLanguageModel();

    bool load_from_file(const std::string& path);
    bool load_from_memory(const uint8_t* data, size_t size);
    bool is_loaded() const;

    // Score P(curr_id | prev_id). prev_id == 0 denotes BOS.
    float score_bigram(uint16_t prev_id, uint16_t curr_id) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::vector<HandwriteCandidate> decode_ctc_prefix_beam(
    const float* log_probs,
    int num_frames,
    int num_classes,
    const std::vector<std::string>& vocab,
    const BeamConfig& cfg,
    int top_k = 10,
    const ShlmLanguageModel* lm = nullptr);

class HandwriteEngine {
public:
    HandwriteEngine();
    ~HandwriteEngine();

    bool load_model_from_file(const std::string& shw_path);
    bool load_model_from_memory(const uint8_t* data, size_t size);
    bool load_lm_from_file(const std::string& shlm_path);
    bool load_lm_from_memory(const uint8_t* data, size_t size);
    bool is_loaded() const;

    void set_beam_config(const BeamConfig& cfg);
    const ShwModel& model() const { return model_; }

    std::vector<HandwriteCandidate> recognize(
        const StrokePoint* points,
        int num_points,
        int top_k = 10) const;

private:
    ShwModel model_;
    ShlmLanguageModel lm_;
    BeamConfig beam_cfg_;
};

}  // namespace sumire::handwrite
