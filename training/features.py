"""10-dimensional online handwriting feature extraction.

Designed to match the C++17 Android implementation (`runtime/cpp/features.cpp`)
bit-for-bit. Operates directly on Sumire's `HandwritingPoint` ink-space strokes
(canvas height = 1.0, aspect ratio preserved) and handles single-char, horizontal
continuous, and overlapping continuous writing uniformly.

Feature vector per frame t (FEATURE_DIM = 10):
  0: dx            - normalized horizontal delta from previous point (or pen-up jump)
  1: dy            - normalized vertical delta from previous point (or pen-up jump)
  2: y_norm        - vertical position relative to writing line center
  3: sin_theta     - stroke tangent sin(theta)
  4: cos_theta     - stroke tangent cos(theta)
  5: d_sin         - curvature change sin(theta_t) - sin(theta_{t-1})
  6: d_cos         - curvature change cos(theta_t) - cos(theta_{t-1})
  7: pen_down      - 1.0 while drawing, 0.0 for inter-stroke pen-up jump token
  8: stroke_start  - 1.0 on the first drawn point of each stroke
  9: stroke_end    - 1.0 on the last drawn point of each stroke
"""

from __future__ import annotations

import math

import numpy as np

FEATURE_DIM = 10
DEFAULT_RESAMPLE_STEP = 0.06
MAX_SEQUENCE_FRAMES = 512
JUMP_CLAMP = 3.0
MIN_Y_SPAN = 0.28


def _resample_stroke(pts: np.ndarray, step: float, min_pts: int = 3) -> np.ndarray:
    if len(pts) <= 1:
        return np.repeat(pts[:1], min_pts, axis=0).astype(np.float32)
    diffs = np.diff(pts, axis=0)
    lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    total = float(cum[-1])
    if total < 1e-6:
        return np.repeat(pts[:1], min_pts, axis=0).astype(np.float32)
    n_out = max(min_pts, int(math.ceil(total / step)) + 1)
    target = np.linspace(0.0, total, n_out, dtype=np.float32)
    rx = np.interp(target, cum, pts[:, 0]).astype(np.float32)
    ry = np.interp(target, cum, pts[:, 1]).astype(np.float32)
    return np.stack([rx, ry], axis=1)


def extract_features(
    strokes: list[np.ndarray],
    resample_step: float = DEFAULT_RESAMPLE_STEP,
    max_frames: int = MAX_SEQUENCE_FRAMES,
) -> np.ndarray:
    """Convert raw ink-space strokes into [T, 10] float32 feature sequence."""
    valid = [
        np.asarray(st, dtype=np.float32)
        for st in strokes
        if st is not None and len(st) > 0
    ]
    if not valid:
        return np.zeros((1, FEATURE_DIM), dtype=np.float32)

    # 1. Global Y-span normalization (preserves aspect ratio & handles arbitrary horizontal length)
    all_pts = np.concatenate(valid, axis=0)
    y_min = float(all_pts[:, 1].min())
    y_max = float(all_pts[:, 1].max())
    y_mid = 0.5 * (y_min + y_max)
    scale = max(y_max - y_min, MIN_Y_SPAN)
    inv_scale = 1.0 / scale
    x_origin = float(valid[0][0, 0])

    norm_strokes: list[np.ndarray] = []
    total_arc = 0.0
    for st in valid:
        ns = np.empty_like(st, dtype=np.float32)
        ns[:, 0] = (st[:, 0] - x_origin) * inv_scale
        ns[:, 1] = (st[:, 1] - y_mid) * inv_scale
        if len(ns) >= 2:
            total_arc += float(np.linalg.norm(np.diff(ns, axis=0), axis=1).sum())
        norm_strokes.append(ns)

    # Adapt step slightly if very long multi-character sequence would exceed max_frames
    budget_pts = max(16, max_frames - len(norm_strokes) * 3)
    eff_step = max(resample_step, total_arc / float(budget_pts))

    resampled = [_resample_stroke(ns, step=eff_step, min_pts=3) for ns in norm_strokes]

    # 2. Build flat frame sequence with explicit pen-up jump tokens between strokes
    rows: list[list[float]] = []
    prev_x = float(resampled[0][0, 0])
    prev_y = float(resampled[0][0, 1])
    prev_sin = 0.0
    prev_cos = 1.0

    for s_idx, st in enumerate(resampled):
        n = len(st)
        # Inter-stroke pen-up jump token (key signal for horizontal advance & overlap carriage-return)
        if s_idx > 0:
            jx = float(st[0, 0]) - prev_x
            jy = float(st[0, 1]) - prev_y
            j_norm = math.hypot(jx, jy)
            if j_norm > 1e-6:
                j_sin = jy / j_norm
                j_cos = jx / j_norm
            else:
                j_sin, j_cos = 0.0, 0.0
            rows.append([
                max(-JUMP_CLAMP, min(JUMP_CLAMP, jx)),
                max(-JUMP_CLAMP, min(JUMP_CLAMP, jy)),
                max(-2.0, min(2.0, 0.5 * (prev_y + float(st[0, 1])))),
                j_sin,
                j_cos,
                0.0,
                0.0,
                0.0,  # pen_down = 0
                0.0,  # stroke_start
                0.0,  # stroke_end
            ])
            prev_x = float(st[0, 0])
            prev_y = float(st[0, 1])
            prev_sin = j_sin
            prev_cos = j_cos

        for i in range(n):
            x = float(st[i, 0])
            y = float(st[i, 1])
            dx = 0.0 if i == 0 else (x - prev_x)
            dy = 0.0 if i == 0 else (y - prev_y)

            # Tangent direction using forward/central difference
            if i + 1 < n:
                tx = float(st[i + 1, 0]) - x
                ty = float(st[i + 1, 1]) - y
            elif i > 0:
                tx = x - float(st[i - 1, 0])
                ty = y - float(st[i - 1, 1])
            else:
                tx, ty = 0.0, 0.0
            tn = math.hypot(tx, ty)
            if tn > 1e-6:
                st_sin = ty / tn
                st_cos = tx / tn
            else:
                st_sin, st_cos = prev_sin, prev_cos

            d_sin = 0.0 if i == 0 else (st_sin - prev_sin)
            d_cos = 0.0 if i == 0 else (st_cos - prev_cos)

            rows.append([
                max(-JUMP_CLAMP, min(JUMP_CLAMP, dx)),
                max(-JUMP_CLAMP, min(JUMP_CLAMP, dy)),
                max(-2.0, min(2.0, y)),
                st_sin,
                st_cos,
                d_sin,
                d_cos,
                1.0,                         # pen_down = 1
                1.0 if i == 0 else 0.0,      # stroke_start
                1.0 if i == n - 1 else 0.0,  # stroke_end
            ])
            prev_x, prev_y = x, y
            prev_sin, prev_cos = st_sin, st_cos

            if len(rows) >= max_frames:
                break
        if len(rows) >= max_frames:
            break

    return np.asarray(rows, dtype=np.float32)
