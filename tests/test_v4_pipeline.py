"""Unit tests for V4 ARAN + 7ch Crossing-Safe Orientation + Dual-Head 2D/CTC pipeline."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from data_pipeline.dataset_v4 import SumireV4Dataset, collate_v4_batch
from training.infer_v4 import PythonShlm
from training.model_v4 import SumireVisualDualNet
from training.rasterizer_v4 import ink_to_orientation_7ch, rasterize_strokes_v4
from vocab import load_vocab


class TestV4Pipeline(unittest.TestCase):
    def test_aran_compresses_wide_single_and_preserves_crossings(self) -> None:
        # Wide cross '+' (aspect = 1.62) -> ARAN should map to compact W <= 64 and preserve BOTH 0° and 90°!
        cross = [
            np.array([[0.0, 0.5], [1.62, 0.5]], dtype=np.float32),
            np.array([[0.81, 0.0], [0.81, 1.0]], dtype=np.float32),
        ]
        feat, is_single = rasterize_strokes_v4(cross)
        self.assertTrue(is_single)
        self.assertEqual(feat.shape[0], 7)
        self.assertEqual(feat.shape[1], 48)
        self.assertLessEqual(feat.shape[2], 64)
        # Center crossing pixel must have BOTH horizontal (Ch1) and vertical (Ch3) active!
        cy, cx = 24, feat.shape[2] // 2
        self.assertGreater(float(feat[1, cy - 1 : cy + 2, cx - 1 : cx + 2].max()), 0.85)
        self.assertGreater(float(feat[3, cy - 1 : cy + 2, cx - 1 : cx + 2].max()), 0.85)

    def test_font_structure_tensor_orientation(self) -> None:
        # Pure horizontal bar image -> Ch1 (0°) should strongly dominate Ch3 (90°)
        img = np.zeros((48, 48), dtype=np.float32)
        img[22:26, 6:42] = 1.0
        feat = ink_to_orientation_7ch(img)
        self.assertEqual(feat.shape, (7, 48, 48))
        self.assertGreater(float(feat[1].sum()), float(feat[3].sum()) * 3.0)
        self.assertEqual(float(np.abs(feat[5:]).sum()), 0.0)

    def test_dual_head_model_shapes_and_size(self) -> None:
        model = SumireVisualDualNet(num_classes=3356, in_channels=7, c3=160, c4=224, gru_hidden=128)
        model.eval()
        x = torch.randn(2, 7, 48, 128)
        widths = torch.tensor([56, 128], dtype=torch.long)
        out = model(x, widths, run_single_head=True, run_ctc_head=True)
        self.assertEqual(tuple(out["single_logits"].shape), (2, 3356))
        self.assertEqual(tuple(out["log_probs"].shape), (2, 32, 3356))
        self.assertEqual(out["out_lengths"].tolist(), [14, 32])
        self.assertLessEqual(model.estimate_shw3_int8_mb(), 2.85)

    def test_v4_dataset_and_collate(self) -> None:
        if not Path("data/processed/base_strokes_v1.json").is_file():
            self.skipTest("base_strokes_v1.json not present")
        vocab = load_vocab()
        ds = SumireV4Dataset(vocab, subset="proto", samples_per_epoch=8, heldout_eval=False)
        self.assertGreater(len(ds.radical_groups), 2500)
        batch = [ds[i] for i in range(4)]
        imgs, widths, tgts, tgt_lens, texts, is_single = collate_v4_batch(batch)
        self.assertEqual(imgs.shape[:3], (4, 7, 48))
        self.assertEqual(len(texts), 4)
        self.assertEqual(is_single.shape, (4,))

    def test_python_shlm_v2_scores_japanese(self) -> None:
        shlm_path = Path("outputs/sumire_handwrite_v3.shlm")
        if not shlm_path.is_file():
            self.skipTest("SHLM v2 not built yet")
        vocab = load_vocab()
        lm = PythonShlm(shlm_path)
        s_real = lm.score_bigram(vocab.char_to_id["東"], vocab.char_to_id["京"])
        s_junk = lm.score_bigram(vocab.char_to_id["東"], vocab.char_to_id["ぬ"])
        self.assertGreater(s_real, s_junk + 2.0)


if __name__ == "__main__":
    unittest.main()
