"""Pillar 4: Unified 3-Mode Online Handwriting Sequence Composer.

Dynamically synthesizes training sequences in Sumire's exact `HandwritingPoint`
ink-space (canvas height = 1.0, aspect ratio preserved, x can exceed 1.0):
  1. Single character (`single`, 25%)
  2. Horizontal continuous multi-character (`horizontal`, 50%)
  3. Overlapping / stacked continuous multi-character (`overlap`, 25%)

Training a single CTC model jointly across all three modes yields true Gboard-like
behavior with zero mode-switching UI required.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from data_pipeline.corpus_builder import TextCurriculumSampler
from data_pipeline.writer_synth import StrokePrototypeBank, synthesize_char_strokes
from vocab import Vocab


@dataclass
class HandwritingSample:
    text: str
    label_ids: list[int]
    strokes: list[np.ndarray]  # Each [N_k, 2] float32 in canvas-height=1.0 ink space
    mode: str                  # "single" | "horizontal" | "overlap"


class SequenceComposer:
    """On-the-fly 3-mode handwriting sample generator."""

    def __init__(
        self,
        bank: StrokePrototypeBank,
        vocab: Vocab,
        corpus: TextCurriculumSampler | None = None,
        mode_probs: tuple[float, float, float] = (0.25, 0.50, 0.25),
        max_horiz_len: int = 7,
        max_overlap_len: int = 5,
    ) -> None:
        self.bank = bank
        self.vocab = vocab
        self.corpus = corpus or TextCurriculumSampler(vocab)
        p0, p1, p2 = mode_probs
        total = p0 + p1 + p2
        self.p_single = p0 / total
        self.p_horiz = (p0 + p1) / total
        self.max_horiz_len = max_horiz_len
        self.max_overlap_len = max_overlap_len

    def sample(
        self,
        rng: random.Random,
        np_rng: np.random.Generator,
        mode: str | None = None,
        text: str | None = None,
        hard_mode: bool = False,
        allow_order_aug: bool = True,
    ) -> HandwritingSample:
        if mode is None:
            u = rng.random()
            if u < self.p_single:
                mode = "single"
            elif u < self.p_horiz:
                mode = "horizontal"
            else:
                mode = "overlap"

        if text is None:
            if mode == "single":
                text = self.corpus.sample_single(rng)
            elif mode == "horizontal":
                text = self.corpus.sample_sequence(rng, min_len=2, max_len=self.max_horiz_len)
            else:
                text = self.corpus.sample_sequence(rng, min_len=2, max_len=self.max_overlap_len)

        profile = self.bank.sample_writer(rng, hard_mode=hard_mode)
        strokes = self._compose_strokes(
            text=text,
            mode=mode,
            profile=profile,
            rng=rng,
            np_rng=np_rng,
            allow_order_aug=allow_order_aug,
        )
        return HandwritingSample(
            text=text,
            label_ids=self.vocab.encode(text),
            strokes=strokes,
            mode=mode,
        )

    def _compose_strokes(
        self,
        text: str,
        mode: str,
        profile,
        rng: random.Random,
        np_rng: np.random.Generator,
        allow_order_aug: bool,
    ) -> list[np.ndarray]:
        all_strokes: list[np.ndarray] = []

        if mode == "single":
            char_h = rng.uniform(0.42, 0.88)
            ox = rng.uniform(0.08, 1.40)
            oy = rng.uniform(0.05, max(0.06, 0.95 - char_h))
            sts = synthesize_char_strokes(
                self.bank, text[0], profile, rng, np_rng, allow_order_aug=allow_order_aug
            )
            for s in sts:
                out = s.copy()
                out[:, 0] = ox + out[:, 0] * char_h
                out[:, 1] = oy + out[:, 1] * char_h
                all_strokes.append(out)
            return all_strokes

        if mode == "horizontal":
            base_h = rng.uniform(0.40, 0.78)
            cursor_x = rng.uniform(0.05, 0.30)
            base_y = rng.uniform(0.08, max(0.10, 0.92 - base_h))
            # Realistic gentle handwriting line slope & wave
            slope_y = rng.uniform(-0.04, 0.04)
            wave_amp = rng.uniform(0.0, 0.035)
            wave_phase = rng.uniform(0.0, 2.0 * math.pi)
            spacing_ratio = rng.uniform(0.82, 1.24)

            for idx, ch in enumerate(text):
                ch_h = base_h * rng.uniform(0.88, 1.12)
                sts = synthesize_char_strokes(
                    self.bank, ch, profile, rng, np_rng, allow_order_aug=allow_order_aug
                )
                if not sts:
                    continue
                y_off = (
                    base_y
                    + (base_h - ch_h) * 0.5
                    + idx * slope_y * base_h
                    + wave_amp * math.sin(idx * 0.9 + wave_phase)
                )
                pts_cat = np.concatenate(sts, axis=0)
                char_w = max(0.32, float(pts_cat[:, 0].max() - pts_cat[:, 0].min()))

                for s in sts:
                    out = s.copy()
                    out[:, 0] = cursor_x + out[:, 0] * ch_h
                    out[:, 1] = y_off + out[:, 1] * ch_h
                    all_strokes.append(out)

                advance = max(char_w, 0.65) * ch_h * spacing_ratio * rng.uniform(0.90, 1.12)
                cursor_x += advance
            return all_strokes

        # Mode == "overlap": characters written stacked on top of each other in the same area
        base_h = rng.uniform(0.50, 0.85)
        anchor_x = rng.uniform(0.15, 0.85)
        anchor_y = rng.uniform(0.06, max(0.08, 0.94 - base_h))

        for idx, ch in enumerate(text):
            ch_h = base_h * rng.uniform(0.88, 1.12)
            sts = synthesize_char_strokes(
                self.bank, ch, profile, rng, np_rng, allow_order_aug=allow_order_aug
            )
            if not sts:
                continue
            # Slight realistic hand drift while stacking characters in the same box
            drift_x = rng.uniform(-0.18, 0.24) * base_h if idx > 0 else 0.0
            drift_y = rng.uniform(-0.12, 0.12) * base_h if idx > 0 else 0.0
            ox = anchor_x + drift_x
            oy = anchor_y + drift_y
            for s in sts:
                out = s.copy()
                out[:, 0] = ox + out[:, 0] * ch_h
                out[:, 1] = oy + out[:, 1] * ch_h
                all_strokes.append(out)
        return all_strokes
