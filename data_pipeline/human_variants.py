"""Apache-2.0 real-human stroke-count and shape variants for Japanese kana and common kanji.

Textbook / GlyphWiki templates only encode rigid canonical stroke counts (e.g. 4-stroke き,
3-stroke さ, 4-stroke ふ, 3-stroke 口). Real human writers routinely connect strokes, vary loop
openness, and use casual shorthand forms. This module supplies authentic alternative templates
in [0, 1] x [0, 1] coordinates so V3 generalizes cleanly to natural human handwriting.
"""

from __future__ import annotations

import math
import numpy as np

from data_pipeline.canonical_kana import _arc, _chain, _cubic, _line, _quad, _add_dakuten
from data_pipeline.glyphwiki_parser import resample_polyline


def _to_strokes(raw_list: list[list[tuple[float, float]]]) -> list[np.ndarray]:
    return [
        resample_polyline(np.asarray(st, dtype=np.float32), step=0.05)
        for st in raw_list
    ]


def build_human_variants() -> dict[str, list[list[np.ndarray]]]:
    """Return mapping char -> list of alternative real-human stroke sets."""
    variants: dict[str, list[list[np.ndarray]]] = {}

    def add(ch: str, raw_strokes: list[list[tuple[float, float]]]) -> None:
        variants.setdefault(ch, []).append(_to_strokes(raw_strokes))

    # --- き: 3-stroke connected human form (very common!) ---
    ki_connected_1 = [
        _quad((0.24, 0.25), (0.50, 0.22), (0.76, 0.19)),
        _quad((0.22, 0.44), (0.50, 0.41), (0.80, 0.37)),
        _chain(
            _quad((0.44, 0.12), (0.56, 0.38), (0.68, 0.62)),
            _cubic((0.68, 0.62), (0.64, 0.68), (0.30, 0.60), (0.28, 0.74)),
            _quad((0.28, 0.74), (0.42, 0.90), (0.70, 0.86)),
        ),
    ]
    ki_connected_2 = [
        _quad((0.26, 0.26), (0.52, 0.24), (0.74, 0.21)),
        _quad((0.24, 0.46), (0.50, 0.43), (0.78, 0.40)),
        _chain(
            _quad((0.46, 0.13), (0.58, 0.40), (0.66, 0.64)),
            _cubic((0.66, 0.64), (0.48, 0.54), (0.24, 0.64), (0.32, 0.79)),
            _quad((0.32, 0.79), (0.50, 0.90), (0.74, 0.84)),
        ),
    ]
    add("き", ki_connected_1)
    add("き", ki_connected_2)
    variants.setdefault("ぎ", []).append(_add_dakuten(_to_strokes(ki_connected_1)))
    variants.setdefault("ぎ", []).append(_add_dakuten(_to_strokes(ki_connected_2)))

    # --- さ: 2-stroke connected human form (most adults write this!) ---
    sa_connected_1 = [
        _quad((0.22, 0.32), (0.50, 0.28), (0.80, 0.24)),
        _chain(
            _quad((0.44, 0.13), (0.56, 0.38), (0.70, 0.60)),
            _cubic((0.70, 0.60), (0.58, 0.66), (0.26, 0.58), (0.26, 0.74)),
            _quad((0.26, 0.74), (0.40, 0.90), (0.70, 0.86)),
        ),
    ]
    sa_connected_2 = [
        _quad((0.24, 0.34), (0.52, 0.30), (0.78, 0.26)),
        _chain(
            _quad((0.46, 0.14), (0.58, 0.40), (0.68, 0.62)),
            _cubic((0.68, 0.62), (0.46, 0.52), (0.22, 0.66), (0.32, 0.82)),
            _quad((0.32, 0.82), (0.52, 0.91), (0.74, 0.85)),
        ),
    ]
    add("さ", sa_connected_1)
    add("さ", sa_connected_2)
    variants.setdefault("ざ", []).append(_add_dakuten(_to_strokes(sa_connected_1)))
    variants.setdefault("ざ", []).append(_add_dakuten(_to_strokes(sa_connected_2)))

    # --- め: diverse human open-tail forms (never closing bottom-right loop) ---
    # Variant 1: wide round loop, clean bottom sweep
    add("め", [
        _quad((0.24, 0.24), (0.26, 0.56), (0.40, 0.80)),
        _chain(
            _quad((0.64, 0.18), (0.52, 0.62), (0.26, 0.76)),
            _cubic((0.26, 0.76), (0.12, 0.66), (0.24, 0.34), (0.58, 0.34)),
            _cubic((0.58, 0.34), (0.88, 0.36), (0.86, 0.78), (0.54, 0.86)),
        ),
    ])
    # Variant 2: fast casual mouse/finger め (shorter tail, slightly upright)
    add("め", [
        _quad((0.26, 0.22), (0.30, 0.54), (0.44, 0.76)),
        _chain(
            _quad((0.60, 0.16), (0.48, 0.58), (0.24, 0.72)),
            _cubic((0.24, 0.72), (0.14, 0.58), (0.30, 0.32), (0.60, 0.34)),
            _cubic((0.60, 0.34), (0.84, 0.38), (0.82, 0.72), (0.60, 0.84)),
        ),
    ])
    # Variant 3: slightly flared open bottom-right tail (no loop!)
    add("め", [
        _quad((0.22, 0.26), (0.28, 0.58), (0.38, 0.82)),
        _chain(
            _quad((0.66, 0.20), (0.50, 0.66), (0.24, 0.78)),
            _cubic((0.24, 0.78), (0.12, 0.62), (0.28, 0.30), (0.62, 0.32)),
            _cubic((0.62, 0.32), (0.90, 0.38), (0.84, 0.80), (0.48, 0.86)),
        ),
    ])
    # Variant 4: wide natural arch whose right leg ends straight downward (very common in real writing!)
    add("め", [
        _quad((0.22, 0.14), (0.34, 0.50), (0.52, 0.84)),
        _chain(
            _quad((0.64, 0.14), (0.48, 0.54), (0.18, 0.82)),
            _cubic((0.18, 0.82), (0.06, 0.72), (0.18, 0.32), (0.54, 0.28)),
            _cubic((0.54, 0.28), (0.86, 0.30), (0.94, 0.58), (0.92, 0.78)),
        ),
    ])
    # Variant 5: broad rounded dome ending down-right without curling inward
    add("め", [
        _quad((0.26, 0.16), (0.36, 0.50), (0.48, 0.82)),
        _chain(
            _quad((0.66, 0.18), (0.46, 0.58), (0.16, 0.80)),
            _cubic((0.16, 0.80), (0.08, 0.58), (0.24, 0.28), (0.56, 0.28)),
            _cubic((0.56, 0.28), (0.84, 0.32), (0.90, 0.62), (0.84, 0.84)),
        ),
    ])

    # --- ぬ: distinct closed bottom-right loop (small tight loop to big clear loop) ---
    # Variant 1: medium crisp loop
    add("ぬ", [
        _quad((0.22, 0.22), (0.26, 0.54), (0.38, 0.78)),
        _chain(
            _quad((0.58, 0.16), (0.46, 0.60), (0.22, 0.74)),
            _cubic((0.22, 0.74), (0.12, 0.60), (0.26, 0.32), (0.58, 0.32)),
            _cubic((0.58, 0.32), (0.84, 0.36), (0.86, 0.78), (0.64, 0.84)),
            _cubic((0.64, 0.84), (0.50, 0.82), (0.54, 0.64), (0.72, 0.68)),
            _quad((0.72, 0.68), (0.84, 0.72), (0.90, 0.82)),
        ),
    ])
    # Variant 2: small tight bottom-right loop
    add("ぬ", [
        _quad((0.24, 0.24), (0.28, 0.54), (0.40, 0.76)),
        _chain(
            _quad((0.60, 0.18), (0.48, 0.62), (0.24, 0.74)),
            _cubic((0.24, 0.74), (0.14, 0.60), (0.28, 0.34), (0.58, 0.34)),
            _cubic((0.58, 0.34), (0.84, 0.40), (0.82, 0.78), (0.68, 0.82)),
            _cubic((0.68, 0.82), (0.58, 0.80), (0.60, 0.69), (0.74, 0.72)),
            _quad((0.74, 0.72), (0.84, 0.76), (0.90, 0.84)),
        ),
    ])

    # --- す: diverse human loops (small tight loop, medium loop, wide loop, varied sweep) ---
    # Variant 1: medium clear loop
    add("す", [
        _quad((0.18, 0.26), (0.50, 0.24), (0.84, 0.22)),
        _chain(
            _quad((0.60, 0.10), (0.60, 0.34), (0.58, 0.52)),
            _cubic((0.58, 0.52), (0.54, 0.66), (0.34, 0.64), (0.36, 0.48)),
            _cubic((0.36, 0.48), (0.40, 0.36), (0.60, 0.40), (0.60, 0.58)),
            _quad((0.60, 0.58), (0.58, 0.78), (0.38, 0.90)),
        ),
    ])
    # Variant 2: compact tight loop (very common fast handwriting)
    add("す", [
        _quad((0.20, 0.28), (0.52, 0.26), (0.82, 0.24)),
        _chain(
            _quad((0.58, 0.12), (0.58, 0.36), (0.56, 0.54)),
            _cubic((0.56, 0.54), (0.50, 0.62), (0.40, 0.58), (0.42, 0.48)),
            _cubic((0.42, 0.48), (0.46, 0.42), (0.58, 0.44), (0.58, 0.60)),
            _quad((0.58, 0.60), (0.54, 0.78), (0.36, 0.88)),
        ),
    ])
    # Variant 3: wide lower loop, gentle left sweep
    add("す", [
        _quad((0.16, 0.24), (0.48, 0.23), (0.82, 0.21)),
        _chain(
            _quad((0.56, 0.10), (0.56, 0.38), (0.56, 0.58)),
            _cubic((0.56, 0.58), (0.50, 0.72), (0.30, 0.68), (0.32, 0.50)),
            _cubic((0.32, 0.50), (0.36, 0.38), (0.58, 0.42), (0.58, 0.64)),
            _quad((0.58, 0.64), (0.56, 0.80), (0.42, 0.90)),
        ),
    ])
    variants.setdefault("ず", []).append(_add_dakuten(_to_strokes([
        _quad((0.18, 0.26), (0.48, 0.24), (0.76, 0.22)),
        _chain(
            _quad((0.56, 0.12), (0.56, 0.36), (0.54, 0.54)),
            _cubic((0.54, 0.54), (0.48, 0.64), (0.34, 0.60), (0.36, 0.48)),
            _cubic((0.36, 0.48), (0.40, 0.38), (0.56, 0.42), (0.56, 0.60)),
            _quad((0.56, 0.60), (0.54, 0.78), (0.36, 0.88)),
        ),
    ])))

    # --- お: distinct wide right arc + upper-right dot ---
    add("お", [
        _quad((0.18, 0.30), (0.36, 0.28), (0.54, 0.26)),
        _chain(
            _quad((0.36, 0.12), (0.35, 0.48), (0.36, 0.80)),
            _cubic((0.36, 0.80), (0.24, 0.86), (0.14, 0.72), (0.28, 0.56)),
            _cubic((0.28, 0.56), (0.56, 0.42), (0.86, 0.54), (0.78, 0.78)),
            _quad((0.78, 0.78), (0.72, 0.88), (0.58, 0.88)),
        ),
        _line((0.70, 0.22), (0.84, 0.34), 6),
    ])

    # --- ふ: 2-stroke & 3-stroke connected human forms ---
    fu_2 = [
        _chain(
            _line((0.42, 0.14), (0.56, 0.24), 6),
            _cubic((0.56, 0.24), (0.38, 0.42), (0.64, 0.56), (0.60, 0.76)),
            _quad((0.60, 0.76), (0.52, 0.86), (0.38, 0.80)),
        ),
        _line((0.20, 0.60), (0.16, 0.76), 6),
        _line((0.74, 0.56), (0.88, 0.74), 6),
    ]
    add("ふ", fu_2)
    variants.setdefault("ぶ", []).append(_add_dakuten(_to_strokes(fu_2)))

    # --- そ: classic 1-stroke Z-curve human form ---
    so_1 = [
        _chain(
            _line((0.32, 0.18), (0.68, 0.18), 7),
            _line((0.68, 0.18), (0.22, 0.48), 9),
            _quad((0.22, 0.48), (0.54, 0.44), (0.84, 0.42)),
            _cubic((0.84, 0.42), (0.44, 0.52), (0.38, 0.78), (0.70, 0.86)),
        ),
    ]
    add("そ", so_1)
    variants.setdefault("ぞ", []).append(_add_dakuten(_to_strokes(so_1)))

    # --- り: 1-stroke connected human form ---
    add("り", [
        _chain(
            _quad((0.30, 0.18), (0.26, 0.44), (0.32, 0.64)),
            _quad((0.32, 0.64), (0.50, 0.42), (0.68, 0.22)),
            _cubic((0.68, 0.22), (0.74, 0.48), (0.66, 0.74), (0.46, 0.88)),
        ),
    ])

    # --- わ / れ / ね: distinct human variations ---
    add("れ", [
        _line((0.32, 0.14), (0.32, 0.86), 9),
        _chain(
            _line((0.16, 0.34), (0.42, 0.30), 6),
            _line((0.42, 0.30), (0.16, 0.66), 8),
            _cubic((0.16, 0.66), (0.46, 0.34), (0.78, 0.32), (0.72, 0.72)),
            _quad((0.72, 0.72), (0.74, 0.86), (0.88, 0.80)),
        ),
    ])
    add("ね", [
        _line((0.32, 0.14), (0.32, 0.86), 9),
        _chain(
            _line((0.16, 0.34), (0.42, 0.30), 6),
            _line((0.42, 0.30), (0.16, 0.66), 8),
            _cubic((0.16, 0.66), (0.48, 0.30), (0.82, 0.34), (0.78, 0.78)),
            _cubic((0.78, 0.78), (0.64, 0.86), (0.54, 0.72), (0.68, 0.68)),
            _quad((0.68, 0.68), (0.80, 0.72), (0.88, 0.84)),
        ),
    ])

    # --- シ / ツ / ソ / ン: canonical direction with human casual spacing ---
    # シ: two vertically stacked dots on left + UPWARD sweep from bottom-left to top-right
    add("シ", [
        _line((0.24, 0.22), (0.38, 0.30), 5),
        _line((0.18, 0.44), (0.32, 0.52), 5),
        _quad((0.28, 0.82), (0.60, 0.66), (0.84, 0.28)),
    ])
    # ツ: two horizontal dots on top + DOWNWARD sweep from top-right to bottom-left
    add("ツ", [
        _line((0.22, 0.22), (0.30, 0.38), 5),
        _line((0.46, 0.18), (0.54, 0.34), 5),
        _quad((0.80, 0.24), (0.68, 0.62), (0.34, 0.86)),
    ])
    # ン: single left dot + UPWARD sweep from bottom-left to top-right
    add("ン", [
        _line((0.24, 0.26), (0.40, 0.36), 5),
        _quad((0.26, 0.80), (0.58, 0.64), (0.84, 0.28)),
    ])
    # ソ: single top-left dot + DOWNWARD sweep from top-right to bottom-left
    add("ソ", [
        _line((0.24, 0.22), (0.36, 0.42), 5),
        _quad((0.78, 0.22), (0.66, 0.60), (0.34, 0.86)),
    ])

    # --- Common Kanji human stroke-count shortcuts ---
    # 口: 2-stroke (left+bottom as L, top+right as ┐)
    add("口", [
        _chain(_line((0.22, 0.24), (0.24, 0.78), 7), _line((0.24, 0.78), (0.78, 0.78), 7)),
        _chain(_line((0.22, 0.24), (0.78, 0.24), 7), _line((0.78, 0.24), (0.78, 0.78), 7)),
    ])
    # 日: 3-stroke (L-outer + top-right + middle bar)
    add("日", [
        _chain(_line((0.26, 0.18), (0.26, 0.84), 8), _line((0.26, 0.84), (0.74, 0.84), 7)),
        _chain(_line((0.26, 0.18), (0.74, 0.18), 7), _line((0.74, 0.18), (0.74, 0.84), 8)),
        _line((0.28, 0.50), (0.72, 0.50), 6),
    ])
    # 田: 4-stroke (2-stroke box + cross)
    add("田", [
        _chain(_line((0.20, 0.20), (0.22, 0.82), 7), _line((0.22, 0.82), (0.80, 0.82), 7)),
        _chain(_line((0.20, 0.20), (0.80, 0.20), 7), _line((0.80, 0.20), (0.78, 0.82), 7)),
        _line((0.50, 0.20), (0.50, 0.82), 7),
        _line((0.22, 0.50), (0.78, 0.50), 7),
    ])

    return variants
