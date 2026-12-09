"""V4 Inference Engine (Single-Char 2D Spatial Pyramid + Multi-Char CTC + SHLM v2 + Virtual Unstacking)."""

from __future__ import annotations

import bisect
import math
import struct
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from training.build_shlm import LOG_PROB_MAX, LOG_PROB_MIN, SHLM_MAGIC
from training.ctc_decoder import NEG_INF, DecodedCandidate, _logsumexp2
from training.model_v4 import SumireVisualDualNet
from training.rasterizer_v4 import rasterize_strokes_v4
from training.unstack_v3 import _group_x_bounds, _group_y_bounds, _iou_2d, virtual_unstack_groups
from vocab import BLANK_ID, Vocab, load_vocab


class PythonShlm:
    """Pure-Python reader for SHLM binary (`outputs/sumire_handwrite_v3.shlm`) matching C++ runtime."""

    def __init__(self, path: Path) -> None:
        data = path.read_bytes()
        if data[:4] != SHLM_MAGIC:
            raise ValueError(f"Invalid SHLM magic in {path}")
        _, num_classes, num_bigrams, _ = struct.unpack_from("<IIII", data, 4)
        off = 20
        self.num_classes = num_classes
        self.unigram_lp = struct.unpack_from(f"<{num_classes}f", data, off)
        off += 4 * num_classes
        self.keys = struct.unpack_from(f"<{num_bigrams}I", data, off) if num_bigrams else ()
        off += 4 * num_bigrams
        self.vals = data[off : off + num_bigrams]

    def score_bigram(self, prev_id: int, curr_id: int) -> float:
        key = ((prev_id & 0xFFFF) << 16) | (curr_id & 0xFFFF)
        idx = bisect.bisect_left(self.keys, key)
        if idx < len(self.keys) and self.keys[idx] == key:
            q = self.vals[idx]
            return LOG_PROB_MIN + (q / 255.0) * (LOG_PROB_MAX - LOG_PROB_MIN)
        if 0 < curr_id < self.num_classes:
            return self.unigram_lp[curr_id] - 0.8
        return -9.5


def ctc_beam_with_shlm(
    log_probs: np.ndarray,
    vocab: Vocab,
    lm: PythonShlm | None = None,
    beam_width: int = 12,
    top_chars_per_frame: int = 8,
    top_k: int = 8,
    lm_weight: float = 0.22,
    first_char_lm_scale: float = 0.0,
) -> list[DecodedCandidate]:
    """CTC prefix beam search with optional SHLM v2 bigram scoring (0 bias on 1st char!)."""
    T, V = log_probs.shape
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, NEG_INF)}

    for t in range(T):
        frame = log_probs[t]
        p_blank_t = float(frame[BLANK_ID])
        if p_blank_t > -0.005:
            next_beams: dict[tuple[int, ...], tuple[float, float]] = {}
            for pref, (pb, pnb) in beams.items():
                next_beams[pref] = (_logsumexp2(pb, pnb) + p_blank_t, NEG_INF)
            beams = next_beams
            continue

        non_blank = frame[1:]
        k = min(top_chars_per_frame, V - 1)
        top_idx = np.argpartition(non_blank, -k)[-k:]
        top_chars = [(int(i + 1), float(non_blank[i])) for i in top_idx if non_blank[i] > -12.0]

        next_beams = {}
        for pref, (pb, pnb) in beams.items():
            p_tot = _logsumexp2(pb, pnb)
            cur_b, cur_nb = next_beams.get(pref, (NEG_INF, NEG_INF))
            next_beams[pref] = (_logsumexp2(cur_b, p_tot + p_blank_t), cur_nb)

            last_c = pref[-1] if pref else BLANK_ID
            for c, lp_c in top_chars:
                if c == last_c:
                    c_b, c_nb = next_beams.get(pref, (NEG_INF, NEG_INF))
                    next_beams[pref] = (c_b, _logsumexp2(c_nb, pnb + lp_c))
                    if pb > NEG_INF * 0.5:
                        lm_bonus = (
                            lm_weight * lm.score_bigram(last_c, c)
                            if (lm is not None and len(pref) >= 1)
                            else 0.0
                        )
                        new_pref = pref + (c,)
                        n_b, n_nb = next_beams.get(new_pref, (NEG_INF, NEG_INF))
                        next_beams[new_pref] = (n_b, _logsumexp2(n_nb, pb + lp_c + lm_bonus))
                else:
                    if lm is not None:
                        if len(pref) >= 1:
                            lm_bonus = lm_weight * lm.score_bigram(last_c, c)
                        else:
                            lm_bonus = lm_weight * first_char_lm_scale * lm.score_bigram(0, c)
                    else:
                        lm_bonus = 0.0
                    new_pref = pref + (c,)
                    n_b, n_nb = next_beams.get(new_pref, (NEG_INF, NEG_INF))
                    next_beams[new_pref] = (n_b, _logsumexp2(n_nb, p_tot + lp_c + lm_bonus))

        ranked = sorted(next_beams.items(), key=lambda kv: _logsumexp2(kv[1][0], kv[1][1]), reverse=True)
        beams = dict(ranked[:beam_width])

    out: list[DecodedCandidate] = []
    for pref, (pb, pnb) in beams.items():
        if not pref:
            continue
        text = "".join(vocab.tokens[i] for i in pref if 0 < i < len(vocab.tokens))
        if text:
            out.append(DecodedCandidate(text=text, score=_logsumexp2(pb, pnb), token_ids=pref))
    out.sort(key=lambda c: c.score, reverse=True)
    return out[:top_k]


class V4HandwriteRecognizer:
    """Unified V4 Dual-Head Recognizer (Single-Char 2D + Multi-Char CTC + SHLM v2 + Unstack)."""

    def __init__(
        self,
        ckpt_path: Path,
        shlm_path: Path | None = None,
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
        self.lm: PythonShlm | None = PythonShlm(shlm_path) if (shlm_path and shlm_path.is_file()) else None
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        cfg = ckpt.get("config", {})
        self.model = SumireVisualDualNet(
            num_classes=int(cfg.get("num_classes", self.vocab.num_classes)),
            in_channels=int(cfg.get("in_channels", 7)),
            c3=int(cfg.get("c3", 160)),
            c4=int(cfg.get("c4", 224)),
            gru_hidden=int(cfg.get("gru_hidden", 128)),
            dropout=0.0,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    @torch.no_grad()
    def _infer_single_2d(self, strokes: Sequence[np.ndarray], top_k: int = 8) -> list[DecodedCandidate]:
        feat, _ = rasterize_strokes_v4(strokes, include_signed_dir=True, force_single_aran=True)
        x = torch.from_numpy(feat[None]).to(self.device)
        out = self.model(x, run_single_head=True, run_ctc_head=False)
        lp = F.log_softmax(out["single_logits"][0], dim=-1)
        lp[BLANK_ID] = -1e9
        vals, ids = torch.topk(lp, min(top_k, lp.shape[0] - 1))
        return [
            DecodedCandidate(text=self.vocab.tokens[int(idx)], score=float(v), token_ids=(int(idx),))
            for v, idx in zip(vals.cpu().tolist(), ids.cpu().tolist())
        ]

    @torch.no_grad()
    def _infer_ctc(self, strokes: Sequence[np.ndarray], top_k: int = 8, force_multi: bool = True) -> list[DecodedCandidate]:
        feat, _ = rasterize_strokes_v4(
            strokes,
            include_signed_dir=True,
            force_single_aran=(False if force_multi else None),
        )
        x = torch.from_numpy(feat[None]).to(self.device)
        out = self.model(x, run_single_head=False, run_ctc_head=True)
        lp = out["log_probs"][0, : int(out["out_lengths"][0])].cpu().numpy()
        return ctc_beam_with_shlm(lp, self.vocab, lm=self.lm, top_k=top_k)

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

        feat, is_single = rasterize_strokes_v4(clean, include_signed_dir=True)
        if not is_single:
            # Horizontal multi-character writing -> 1 pass CTC + SHLM v2
            return self._infer_ctc(clean, top_k=top_k, force_multi=True)

        # Single compact cluster -> ultra-fast Direct 2D Spatial Pyramid Head!
        single_cands = self._infer_single_2d(clean, top_k=top_k)
        if not enable_unstack or len(clean) < 4 or not single_cands:
            return single_cands

        top0_prob = math.exp(max(-30.0, single_cands[0].score))
        if top0_prob >= 0.72:
            # High confidence valid single character ('国', '回', '飛', '漢', 'め') -> NEVER split!
            return single_cands

        # Check for genuine 2D stacked overlap (e.g. '京' drawn on top of '東')
        all_pts = np.concatenate(clean, axis=0)
        span_x = float(all_pts[:, 0].max() - all_pts[:, 0].min())
        span_y = max(float(all_pts[:, 1].max() - all_pts[:, 1].min()), 1e-4)

        scored_splits: list[tuple[float, int, float]] = []
        for k in range(1, len(clean)):
            g1, g2 = clean[:k], clean[k:]
            iou2 = _iou_2d(g1, g2)
            if iou2 < 0.38:
                continue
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
            p_prev_end, p_next_start = clean[k - 1][-1], clean[k][0]
            jump_back = (
                (float(p_next_start[0] - p_prev_end[0]) < -0.28 * span_x)
                or (float(p_next_start[1] - p_prev_end[1]) < -0.32 * span_y)
            )
            cond_time = (dt_ms >= 600.0) and (iou2 >= 0.40) and (top0_prob < 0.65)
            cond_visual = (top0_prob < 0.38) and (iou2 >= 0.45) and jump_back
            if cond_time or cond_visual:
                balance = 1.0 - abs(k / len(clean) - 0.5)
                prio = (2.0 if cond_time else 0.0) + iou2 + 0.5 * balance
                penalty = 0.12 if cond_time else 0.25
                scored_splits.append((prio, k, penalty))

        if not scored_splits:
            return single_cands

        scored_splits.sort(key=lambda t: t[0], reverse=True)
        best_map: dict[str, DecodedCandidate] = {c.text: c for c in single_cands}
        for _, k, penalty in scored_splits[:3]:
            unstacked = virtual_unstack_groups([clean[:k], clean[k:]])
            split_cands = self._infer_ctc(unstacked, top_k=4, force_multi=True)
            for c in split_cands:
                if len(c.text) < 2:
                    continue
                cal = (c.score / len(c.text)) - penalty
                prev = best_map.get(c.text)
                if prev is None or cal > prev.score:
                    best_map[c.text] = DecodedCandidate(text=c.text, score=cal, token_ids=c.token_ids)

        return sorted(best_map.values(), key=lambda c: c.score, reverse=True)[:top_k]
