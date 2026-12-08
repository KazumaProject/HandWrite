"""End-to-end unit tests for 3-mode composer, features, SumireHandwriteNet, CTC decoder, and SHW1 export."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from data_pipeline.sequence_composer import SequenceComposer
from data_pipeline.writer_synth import StrokePrototypeBank
from training.ctc_decoder import ctc_prefix_beam_search, edit_distance, greedy_decode
from training.export_shw import MAGIC, export_checkpoint_to_shw
from training.features import FEATURE_DIM, extract_features
from training.model import ModelConfig, SumireHandwriteNet
from vocab import load_vocab


class TestFeaturesAndDecoder(unittest.TestCase):
    def test_extract_features_three_modes_and_flat_stroke(self) -> None:
        # Flat horizontal stroke '一' must stay finite and well-scaled
        flat = [np.array([[0.1, 0.5], [0.8, 0.5]], dtype=np.float32)]
        f_flat = extract_features(flat)
        self.assertEqual(f_flat.shape[1], FEATURE_DIM)
        self.assertTrue(np.all(np.isfinite(f_flat)))
        self.assertEqual(float(f_flat[0, 8]), 1.0)   # stroke_start
        self.assertEqual(float(f_flat[-1, 9]), 1.0)  # stroke_end

        # Two strokes -> must contain exactly one pen-up jump token (pen_down == 0)
        two = [
            np.array([[0.2, 0.2], [0.2, 0.8]], dtype=np.float32),
            np.array([[0.2, 0.2], [0.8, 0.2]], dtype=np.float32),
        ]
        f_two = extract_features(two)
        pen_up_count = int((f_two[:, 7] == 0.0).sum())
        self.assertEqual(pen_up_count, 1)

    def test_ctc_prefix_beam_search(self) -> None:
        vocab = load_vocab()
        id_a = vocab.char_to_id["あ"]
        id_i = vocab.char_to_id["い"]
        T, V = 6, vocab.num_classes
        logits = np.full((T, V), -15.0, dtype=np.float32)
        # Frames: blank, あ, あ, blank, い, blank
        seq = [0, id_a, id_a, 0, id_i, 0]
        for t, cid in enumerate(seq):
            logits[t, cid] = 0.0
        # Log-softmax
        m = logits.max(axis=-1, keepdims=True)
        lp = logits - (m + np.log(np.exp(logits - m).sum(axis=-1, keepdims=True)))

        self.assertEqual(greedy_decode(lp, vocab), "あい")
        cands = ctc_prefix_beam_search(lp, vocab, beam_width=8, top_k=5)
        self.assertGreaterEqual(len(cands), 1)
        self.assertEqual(cands[0].text, "あい")
        self.assertEqual(edit_distance("あい", "あう"), 1)


class TestModelsAndExport(unittest.TestCase):
    def test_both_backbones_forward_and_shw_export(self) -> None:
        vocab = load_vocab()
        for backbone in ("tcn_bigru", "tcn_mhsa"):
            cfg = ModelConfig(
                hidden_dim=192,
                tcn_layers=4,
                backbone=backbone,
                global_layers=2,
                num_classes=vocab.num_classes,
            )
            model = SumireHandwriteNet(cfg)
            n_params = model.count_parameters()
            self.assertLess(n_params, 3_000_000, f"{backbone} too large: {n_params}")

            x = torch.randn(2, 64, FEATURE_DIM)
            lengths = torch.tensor([64, 40], dtype=torch.long)
            lp, gate, out_len = model(x, lengths)
            self.assertEqual(lp.shape, (2, 32, vocab.num_classes))
            self.assertEqual(gate.shape, (2, 32))
            self.assertEqual(out_len.tolist(), [32, 20])

            # Test SHW1 INT8 export round-trip size (< 3.5 MB!)
            with tempfile.TemporaryDirectory() as tmp:
                ckpt_p = Path(tmp) / "m.pt"
                shw_p = Path(tmp) / "m.shw"
                torch.save({"config": cfg.__dict__, "model": model.state_dict()}, ckpt_p)
                info = export_checkpoint_to_shw(ckpt_p, Path("vocab/vocab_ja_v1.json"), shw_p)
                self.assertTrue(shw_p.read_bytes().startswith(MAGIC))
                self.assertLess(info["size_mb"], 3.2, f"SHW1 too large: {info['size_mb']} MB")

    def test_three_mode_composer_integration(self) -> None:
        base_path = Path("data/processed/base_strokes_v1.json")
        if not base_path.is_file():
            self.skipTest("base_strokes_v1.json not generated yet")
        vocab = load_vocab()
        bank = StrokePrototypeBank(base_path)
        comp = SequenceComposer(bank, vocab)
        rng = random.Random(123)
        np_rng = np.random.default_rng(123)
        for mode in ("single", "horizontal", "overlap"):
            sample = comp.sample(rng, np_rng, mode=mode)
            feats = extract_features(sample.strokes)
            self.assertEqual(feats.shape[1], FEATURE_DIM)
            self.assertGreater(feats.shape[0], 2)
            self.assertTrue(np.all(np.isfinite(feats)))


if __name__ == "__main__":
    unittest.main()
