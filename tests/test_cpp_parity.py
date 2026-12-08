"""Numerical parity test between PyTorch (FP32) and C++17 ARM NEON runtime (INT8 SHW1)."""

from __future__ import annotations

import random
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from data_pipeline.sequence_composer import SequenceComposer
from data_pipeline.writer_synth import StrokePrototypeBank
from training.build_shlm import SHLM_MAGIC, build_shlm
from training.export_shw import export_checkpoint_to_shw
from training.features import FEATURE_DIM, extract_features
from training.model import ModelConfig, SumireHandwriteNet
from vocab import load_vocab

CLI_BIN = Path("runtime/cpp/build/shw_parity_cli")


def _write_strokes_bin(strokes: list[np.ndarray], path: Path) -> None:
    buf = bytearray()
    for sid, st in enumerate(strokes):
        for x, y in st:
            buf += struct.pack("<ffi", float(x), float(y), int(sid))
    path.write_bytes(bytes(buf))


class TestCppParity(unittest.TestCase):
    def test_features_and_model_parity_both_backbones(self) -> None:
        if not CLI_BIN.is_file():
            self.skipTest(f"C++ binary not built at {CLI_BIN}")
        base_path = Path("data/processed/base_strokes_v1.json")
        if not base_path.is_file():
            self.skipTest("base_strokes_v1.json not generated yet")

        vocab = load_vocab()
        bank = StrokePrototypeBank(base_path)
        comp = SequenceComposer(bank, vocab)
        rng = random.Random(7)
        np_rng = np.random.default_rng(7)

        # Test all 3 modes: single, horizontal continuous, and overlapping continuous
        sample_cases = [
            ("single", "明"),
            ("horizontal", "今日は晴れ"),
            ("overlap", "東京"),
        ]

        for backbone in ("tcn_bigru", "tcn_mhsa"):
            torch.manual_seed(1234)
            cfg = ModelConfig(
                hidden_dim=192,
                tcn_layers=4,
                backbone=backbone,
                global_layers=2,
                dropout=0.0,
                num_classes=vocab.num_classes,
            )
            model = SumireHandwriteNet(cfg).eval()

            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                ckpt_p = tmp_dir / f"{backbone}.pt"
                shw_p = tmp_dir / f"{backbone}.shw"
                torch.save({"config": cfg.__dict__, "model": model.state_dict()}, ckpt_p)
                export_checkpoint_to_shw(ckpt_p, Path("vocab/vocab_ja_v1.json"), shw_p)

                for mode, text in sample_cases:
                    sample = comp.sample(rng, np_rng, mode=mode, text=text)
                    py_feats = extract_features(sample.strokes)

                    strokes_bin = tmp_dir / f"{mode}.bin"
                    cpp_feats_bin = tmp_dir / f"{mode}_feats.bin"
                    cpp_lp_bin = tmp_dir / f"{mode}_lp.bin"
                    _write_strokes_bin(sample.strokes, strokes_bin)

                    proc = subprocess.run(
                        [
                            str(CLI_BIN),
                            str(shw_p),
                            str(strokes_bin),
                            str(cpp_feats_bin),
                            str(cpp_lp_bin),
                            "5",
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    print(f"  [C++ {backbone:9s} | {mode:10s} '{text}'] {proc.stdout.strip()}")

                    # 1. Feature extraction parity (exact FP32 match!)
                    cpp_feats = np.frombuffer(cpp_feats_bin.read_bytes(), dtype=np.float32).reshape(
                        -1, FEATURE_DIM
                    )
                    self.assertEqual(cpp_feats.shape, py_feats.shape)
                    feat_max_diff = float(np.max(np.abs(cpp_feats - py_feats)))
                    self.assertLess(feat_max_diff, 1e-4, f"Feature mismatch: {feat_max_diff}")

                    # 2. Log-probabilities parity (PyTorch FP32 vs C++ per-channel INT8)
                    with torch.no_grad():
                        x = torch.from_numpy(py_feats).unsqueeze(0)
                        py_lp, _, _ = model(x)
                        py_lp_np = py_lp.squeeze(0).numpy()

                    cpp_lp = np.frombuffer(cpp_lp_bin.read_bytes(), dtype=np.float32).reshape(
                        py_lp_np.shape
                    )
                    mean_diff = float(np.mean(np.abs(cpp_lp - py_lp_np)))
                    max_diff = float(np.max(np.abs(cpp_lp - py_lp_np)))
                    # Cosine similarity across flattened log-prob tensors
                    cos = float(
                        np.dot(cpp_lp.ravel(), py_lp_np.ravel())
                        / (np.linalg.norm(cpp_lp) * np.linalg.norm(py_lp_np) + 1e-8)
                    )
                    print(f"    feat_max_diff={feat_max_diff:.2e}  lp_mean_diff={mean_diff:.4f}  lp_max_diff={max_diff:.4f}  cos={cos:.6f}")
                    self.assertLess(mean_diff, 0.04, f"LogProb mean diff too high: {mean_diff}")
                    self.assertGreater(cos, 0.999, f"Cosine similarity too low: {cos}")

    def test_shlm_build_and_ctypes_load(self) -> None:
        from runtime.web_demo.server import NativeHandwriteBridge

        shw_smoke = Path("outputs/smoke_mps.shw")
        if not shw_smoke.is_file():
            self.skipTest("outputs/smoke_mps.shw not found")
        vocab = load_vocab()
        with tempfile.TemporaryDirectory() as tmp:
            shlm_p = Path(tmp) / "test.shlm"
            info = build_shlm(vocab, shlm_p)
            self.assertTrue(shlm_p.read_bytes().startswith(SHLM_MAGIC))
            self.assertGreater(info["num_bigrams"], 500)
            bridge = NativeHandwriteBridge(shw_smoke, shlm_path=shlm_p)
            try:
                self.assertTrue(bridge.shlm_loaded)
                cands, _ = bridge.recognize([[[0.2, 0.2], [0.8, 0.2]]], top_k=5)
                self.assertGreaterEqual(len(cands), 1)
            finally:
                bridge.close()


if __name__ == "__main__":
    unittest.main()
