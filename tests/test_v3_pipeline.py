"""Unit tests for V3 2D Visual-Directional pipeline (rasterizer, dataset, model, BN fusion, unstack)."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from data_pipeline.dataset_v3 import HELDOUT_FONT_IDS, SumireV3Dataset, collate_v3_batch
from training.model_v3 import SumireVisualCRNN, fuse_conv_bn_weights
from training.rasterizer import rasterize_strokes
from training.unstack_v3 import virtual_unstack_groups
from vocab import load_vocab


class TestV3Pipeline(unittest.TestCase):
    def test_rasterizer_shapes_and_flat_single(self) -> None:
        # Flat horizontal '一' must stay compact (W=48..64, NOT blown up to 512!)
        ichi = [np.array([[0.1, 0.5], [0.9, 0.51]], dtype=np.float32)]
        r = rasterize_strokes(ichi)
        self.assertEqual(r.shape[0], 3)
        self.assertEqual(r.shape[1], 48)
        self.assertEqual(r.shape[2] % 8, 0)
        self.assertLessEqual(r.shape[2], 64)
        self.assertGreater(float(r[0].max()), 0.9)
        # Horizontal right-pointing stroke has positive dx
        self.assertGreater(float(r[1].max()), 0.8)

    def test_rasterizer_detrends_sloped_multichar(self) -> None:
        # 4 sloped boxes simulating tilted multi-char writing
        strokes = []
        for i in range(4):
            x0 = i * 1.1
            y0 = 0.35 * x0
            strokes.append(np.array([[x0, y0], [x0 + 0.8, y0], [x0 + 0.8, y0 + 0.8], [x0, y0 + 0.8]], dtype=np.float32))
        r = rasterize_strokes(strokes, detrend=True)
        # After detrending, ink should occupy almost the full active vertical height (not squashed!)
        ys = np.where(r[0] > 0.2)[0]
        self.assertGreater(int(ys.max() - ys.min()), 28)

    def test_model_forward_and_bn_fusion_exact(self) -> None:
        model = SumireVisualCRNN(num_classes=3356, in_channels=3, gru_hidden=160, dropout=0.0)
        model.eval()
        # Populate non-trivial running stats in stage1 BN
        with torch.no_grad():
            model.stage1.bn.running_mean.fill_(0.25)
            model.stage1.bn.running_var.fill_(1.5)
            model.stage1.bn.weight.fill_(1.2)
            model.stage1.bn.bias.fill_(-0.3)

        x = torch.randn(2, 3, 48, 96)
        widths = torch.tensor([48, 96], dtype=torch.long)
        lp, out_lens, gate = model(x, widths)
        self.assertEqual(tuple(lp.shape), (2, 24, 3356))
        self.assertEqual(out_lens.tolist(), [12, 24])
        self.assertEqual(tuple(gate.shape), (2, 24))
        self.assertLessEqual(model.estimate_shw2_int8_mb(), 2.35)

        # Verify Conv+BN fusion parity
        w_f, b_f = fuse_conv_bn_weights(model.stage1.conv, model.stage1.bn)
        with torch.no_grad():
            ref = model.stage1.bn(model.stage1.conv(x))
            fused = torch.nn.functional.conv2d(x, w_f, b_f, stride=2, padding=1)
        self.assertLess(float((ref - fused).abs().max()), 1e-5)

    def test_virtual_unstack_separates_x(self) -> None:
        g1 = [np.array([[0.1, 0.1], [0.9, 0.9]], dtype=np.float32)]
        g2 = [np.array([[0.15, 0.15], [0.85, 0.85]], dtype=np.float32)]
        unstacked = virtual_unstack_groups([g1, g2])
        self.assertEqual(len(unstacked), 2)
        self.assertGreater(float(unstacked[1][:, 0].min()), float(unstacked[0][:, 0].max()))

    def test_dataset_heldout_disjoint_and_collate(self) -> None:
        if not Path("data/processed/base_strokes_v1.json").is_file():
            self.skipTest("base_strokes_v1.json not present")
        vocab = load_vocab()
        ds_tr = SumireV3Dataset(vocab, subset="proto", in_channels=3, samples_per_epoch=8, heldout_eval=False)
        ds_ev = SumireV3Dataset(vocab, subset="proto", in_channels=3, samples_per_epoch=8, heldout_eval=True)
        self.assertEqual(set(ds_tr.font_renderer.font_ids) & HELDOUT_FONT_IDS, set())
        self.assertTrue(set(ds_ev.font_renderer.font_ids).issubset(HELDOUT_FONT_IDS))
        batch = [ds_tr[i] for i in range(4)]
        imgs, widths, tgts, tgt_lens, texts = collate_v3_batch(batch)
        self.assertEqual(imgs.shape[0], 4)
        self.assertEqual(imgs.shape[1], 3)
        self.assertEqual(imgs.shape[2], 48)
        self.assertEqual(imgs.shape[3] % 8, 0)
        self.assertEqual(len(texts), 4)


if __name__ == "__main__":
    unittest.main()
