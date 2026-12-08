// Host CLI for numerical parity verification against PyTorch & CPU latency benchmarking.
// Usage:
//   shw_parity_cli <model.shw> <strokes.bin> <out_feats.bin> <out_logprobs.bin> [iters]
#include "sumire_handwrite.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>

using namespace sumire::handwrite;

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: shw_parity_cli <model.shw> <strokes.bin> <out_feats.bin> <out_lp.bin> [iters]\n";
        return 2;
    }
    const std::string shw_path = argv[1];
    const std::string strokes_path = argv[2];
    const std::string feats_out_path = argv[3];
    const std::string lp_out_path = argv[4];
    const int iters = (argc >= 6) ? std::stoi(argv[5]) : 10;

    HandwriteEngine engine;
    if (!engine.load_model_from_file(shw_path)) {
        std::cerr << "Failed to load SHW1 model: " << shw_path << "\n";
        return 1;
    }

    // Read raw StrokePoint array (float x, float y, int32 stroke_id)
    std::ifstream sf(strokes_path, std::ios::binary | std::ios::ate);
    if (!sf) {
        std::cerr << "Failed to open strokes file: " << strokes_path << "\n";
        return 1;
    }
    size_t sz = static_cast<size_t>(sf.tellg());
    sf.seekg(0, std::ios::beg);
    int n_pts = static_cast<int>(sz / sizeof(StrokePoint));
    std::vector<StrokePoint> pts(static_cast<size_t>(n_pts));
    sf.read(reinterpret_cast<char*>(pts.data()), static_cast<std::streamsize>(n_pts * sizeof(StrokePoint)));

    std::vector<float> feats;
    int t_in = extract_features(pts.data(), n_pts, feats);

    // Disable blank-gate skip (threshold=2.0) when dumping full log_probs for exact parity comparison
    std::vector<float> log_probs;
    int t_out = engine.model().forward_log_probs(feats.data(), t_in, log_probs, 2.0f);

    // Write binary dumps
    {
        std::ofstream ff(feats_out_path, std::ios::binary);
        ff.write(reinterpret_cast<const char*>(feats.data()), static_cast<std::streamsize>(feats.size() * sizeof(float)));
    }
    {
        std::ofstream lf(lp_out_path, std::ios::binary);
        lf.write(reinterpret_cast<const char*>(log_probs.data()), static_cast<std::streamsize>(log_probs.size() * sizeof(float)));
    }

    // Benchmark full end-to-end recognize() latency (including Blank-Gate & CTC Beam Search)
    auto t0 = std::chrono::steady_clock::now();
    std::vector<HandwriteCandidate> cands;
    for (int i = 0; i < iters; ++i) {
        cands = engine.recognize(pts.data(), n_pts, 5);
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / std::max(1, iters);

    std::cout << "backbone=" << engine.model().backbone_type()
              << " t_in=" << t_in
              << " t_out=" << t_out
              << " classes=" << engine.model().num_classes()
              << " avg_ms=" << ms
              << " top1=" << (cands.empty() ? "<empty>" : cands[0].text)
              << "\n";
    return 0;
}
