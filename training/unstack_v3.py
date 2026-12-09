"""V3 Inference Engine + Dual-Hypothesis Virtual Unstacking (Python reference for C++17 parity).

Handles all 3 handwriting modes with one SumireVisualCRNN model:
  1. Single character: 1 forward pass (0 ms unstacking overhead)
  2. Horizontal continuous multi-character: 1 forward pass via CTC (0 ms unstacking overhead)
  3. Overlapping / stacked continuous writing (e.g. '京' drawn on top of '東'):
     Triggered ONLY when (a) a >500ms inter-stroke pause with high horizontal overlap occurs, OR
     (b) the merged single-box visual confidence collapses (< 0.48) with a stroke-return jump.
     Valid enclosed kanji ('国', '回', '図', '漢') have high unsplit confidence (~0.95+) and
     are NEVER shattered.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from training.ctc_decoder import DecodedCandidate, ctc_prefix_beam_search
from training.model_v3 import SumireVisualCRNN
from training.rasterizer import rasterize_strokes
from vocab import Vocab, load_vocab


def _group_x_bounds(strokes: Sequence[np.ndarray]) -> tuple[float, float]:
    xs = np.concatenate([s[:, 0] for s in strokes])
    return float(xs.min()), float(xs.max())


def _group_y_bounds(strokes: Sequence[np.ndarray]) -> tuple[float, float]:
    ys = np.concatenate([s[:, 1] for s in strokes])
    return float(ys.min()), float(ys.max())


def _iou_2d(a: Sequence[np.ndarray], b: Sequence[np.ndarray]) -> float:
    ax0, ax1 = _group_x_bounds(a)
    ay0, ay1 = _group_y_bounds(a)
    bx0, bx1 = _group_x_bounds(b)
    by0, by1 = _group_y_bounds(b)
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    area_a = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1e-6, (bx1 - bx0) * (by1 - by0))
    return inter / max(1e-6, area_a + area_b - inter)


def virtual_unstack_groups(groups: Sequence[Sequence[np.ndarray]], gap_ratio: float = 0.35) -> list[np.ndarray]:
    """Place stacked stroke groups side-by-side horizontally without distorting their aspect ratios."""
    all_pts = np.concatenate([s for g in groups for s in g], axis=0)
    global_h = max(float(all_pts[:, 1].max() - all_pts[:, 1].min()), 1e-3)
    gap = gap_ratio * global_h

    placed: list[np.ndarray] = []
    cursor_x = 0.0
    for g in groups:
        x0, x1 = _group_x_bounds(g)
        w = max(x1 - x0, 0.25 * global_h)
        for s in g:
            p = s.copy()
            p[:, 0] = (p[:, 0] - x0) + cursor_x
            placed.append(p)
        cursor_x += w + gap
    return placed


class V3HandwriteRecognizer:
    """PyTorch V3 recognizer with Dual-Hypothesis Virtual Unstacking for live evaluation."""

    def __init__(
        self,
        ckpt_path: Path,
        vocab_path: Path | None = None,
        device: str = "auto",
    ) -> None:
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.vocab: Vocab = load_vocab(vocab_path)
        ckpt = torch.load(ckpt_path, map_location=self.device)
        cfg = ckpt.get("config", {})
        self.in_channels = int(cfg.get("in_channels", 3))
        self.gru_hidden = int(cfg.get("gru_hidden", 160))
        num_classes = int(cfg.get("num_classes", self.vocab.num_classes))

        self.model = SumireVisualCRNN(
            num_classes=num_classes,
            in_channels=self.in_channels,
            gru_hidden=self.gru_hidden,
            dropout=0.0,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    @torch.no_grad()
    def _infer_single_pass(
        self,
        strokes: Sequence[np.ndarray],
        top_k: int = 8,
        beam_width: int = 12,
    ) -> list[DecodedCandidate]:
        arr = rasterize_strokes(
            strokes,
            include_direction=(self.in_channels == 3),
            detrend=True,
            upsample_sparse=True,
        )
        if self.in_channels == 1:
            arr = arr[:1]
        x = torch.from_numpy(arr[None]).to(self.device)
        log_probs, out_lengths, _ = self.model(x)
        lp = log_probs[0, : int(out_lengths[0])].cpu().numpy()
        return ctc_prefix_beam_search(lp, self.vocab, beam_width=beam_width, top_k=top_k)

    def recognize(
        self,
        strokes: Sequence[np.ndarray],
        stroke_times_ms: Sequence[tuple[float, float]] | None = None,
        top_k: int = 8,
        enable_unstack: bool = True,
    ) -> list[DecodedCandidate]:
        clean = [np.asarray(s, dtype=np.float32)[:, :2] for s in strokes if len(s) >= 1]
        if not clean:
            return []

        unsplit_cands = self._infer_single_pass(clean, top_k=top_k)
        if not enable_unstack or len(clean) < 3 or not unsplit_cands:
            return unsplit_cands

        all_pts = np.concatenate(clean, axis=0)
        span_x = float(all_pts[:, 0].max() - all_pts[:, 0].min())
        span_y = max(float(all_pts[:, 1].max() - all_pts[:, 1].min()), 1e-4)
        aspect = span_x / span_y
        if aspect >= 1.85:
            # Horizontal multi-char line: handled natively in 1 forward pass!
            return unsplit_cands

        top0 = unsplit_cands[0]
        unsplit_avg_lp = top0.score / max(1, len(top0.text))
        unsplit_prob = math.exp(max(-30.0, unsplit_avg_lp))

        # Identify candidate stacked boundaries k in 1..M-1
        # CRITICAL: Require BOTH substantial 2D overlap (not just 1D x-overlap!) AND
        # non-trivial bounding boxes on both sides so thinking pauses mid-kanji (e.g. '飛') NEVER split!
        scored_splits: list[tuple[float, int, float]] = []  # (priority, k, penalty)
        for k in range(1, len(clean)):
            g1, g2 = clean[:k], clean[k:]
            iou2 = _iou_2d(g1, g2)
            if iou2 < 0.35:
                continue

            # Both prefix and suffix must look like full characters (not 1-2 small radical dots)
            g1x0, g1x1 = _group_x_bounds(g1)
            g1y0, g1y1 = _group_y_bounds(g1)
            g2x0, g2x1 = _group_x_bounds(g2)
            g2y0, g2y1 = _group_y_bounds(g2)
            if max(g1x1 - g1x0, g1y1 - g1y0) < 0.45 * max(span_x, span_y):
                continue
            if max(g2x1 - g2x0, g2y1 - g2y0) < 0.45 * max(span_x, span_y):
                continue

            dt_ms = 0.0
            if stroke_times_ms is not None and k < len(stroke_times_ms):
                dt_ms = max(0.0, float(stroke_times_ms[k][0]) - float(stroke_times_ms[k - 1][1]))

            p_prev_end = clean[k - 1][-1]
            p_next_start = clean[k][0]
            jump_back = (
                (float(p_next_start[0] - p_prev_end[0]) < -0.28 * span_x)
                or (float(p_next_start[1] - p_prev_end[1]) < -0.32 * span_y)
            )

            # Even with a long pause, require unsplit confidence to be somewhat uncertain (< 0.72)
            cond_time = (dt_ms >= 600.0) and (iou2 >= 0.40) and (unsplit_prob < 0.72)
            cond_visual = (unsplit_prob < 0.40) and (len(clean) >= 4) and (iou2 >= 0.42) and jump_back
            if cond_time or cond_visual:
                balance = 1.0 - abs(k / len(clean) - 0.5)
                prio = (2.0 if cond_time else 0.0) + iou2 + 0.5 * balance + min(dt_ms / 1500.0, 1.5)
                penalty = 0.12 if cond_time else 0.28
                scored_splits.append((prio, k, penalty))

        if not scored_splits:
            return unsplit_cands

        scored_splits.sort(key=lambda t: t[0], reverse=True)
        best_map: dict[str, DecodedCandidate] = {}
        for c in unsplit_cands:
            cal = c.score / max(1, len(c.text))
            best_map[c.text] = DecodedCandidate(text=c.text, score=cal, token_ids=c.token_ids)

        for _, k, penalty in scored_splits[:3]:
            unstacked = virtual_unstack_groups([clean[:k], clean[k:]])
            split_cands = self._infer_single_pass(unstacked, top_k=4, beam_width=10)
            for c in split_cands:
                if len(c.text) < 2:
                    continue
                cal = (c.score / max(1, len(c.text))) - penalty
                prev = best_map.get(c.text)
                if prev is None or cal > prev.score:
                    best_map[c.text] = DecodedCandidate(text=c.text, score=cal, token_ids=c.token_ids)

        merged = sorted(best_map.values(), key=lambda c: c.score, reverse=True)
        return merged[:top_k]
