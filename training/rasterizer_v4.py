"""V4 ARAN + 7-Channel Crossing-Safe Orientation Rasterizer (DirectMap / Path-Orientation style).

Key breakthroughs over V3:
  1. ARAN (Aspect-Ratio Adaptive Normalization, Liu & Marukawa IEEE TPAMI):
     Single-character inputs map r_orig -> r_new = sqrt(r_orig), automatically normalizing
     wide trackpad/mouse handwriting (e.g. 1.6x '飛'/'め' -> 1.26x) into the CNN's sweet spot
     while preserving narrow ('1', '|') and flat ('一', 'ー') character distinctions.
  2. 7-Channel Crossing-Safe Feature Map [7, 48, W]:
       - Ch 0: Anti-aliased ink intensity [0, 1]
       - Ch 1..4: Undirected 4-orientation tent decomposition (0°, 45°, 90°, 135°), MAX-POOLED
         across strokes so crossing bars ('め', '飛', '鬱', '十') NEVER overwrite each other!
         Identical 4-orientation maps are extracted from static TTF/OTF fonts via 3x3 Structure
         Tensor so fonts and real human strokes share the exact same 5 visual channels!
       - Ch 5..6: Signed stroke direction (dx, dy) * ink (with 60% training dropout; 0 on fonts)
         for disambiguating sloppy シ/ツ and ソ/ン.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from training.rasterizer import (
    DEFAULT_STROKE_RADIUS,
    RASTER_HEIGHT,
    RASTER_MAX_WIDTH,
    RASTER_MIN_WIDTH,
    RASTER_PAD_X,
    RASTER_PAD_Y,
    _detrend_baseline,
    _has_disjoint_horizontal_clusters,
    _upsample_sparse_smooth_stroke,
)

V4_CHANNELS = 7


def _orient4_weights_scalar(ux: float, uy: float) -> tuple[float, float, float, float]:
    """Undirected 4-bin piecewise-linear tent weights at 0°, 45°, 90°, 135° (sum = 1.0)."""
    theta = math.atan2(uy, ux)
    if theta < 0.0:
        theta += math.pi
    if theta >= math.pi:
        theta -= math.pi
    # Map [0, pi) -> [0, 4)
    pos = theta * (4.0 / math.pi)
    k0 = int(math.floor(pos)) & 3
    k1 = (k0 + 1) & 3
    frac = pos - math.floor(pos)
    w = [0.0, 0.0, 0.0, 0.0]
    w[k0] = 1.0 - frac
    w[k1] = frac
    return w[0], w[1], w[2], w[3]


def _box3(a: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy 3x3 weighted (1-2-1) smoothing filter."""
    p = np.pad(a, 1, mode="edge")
    # Separable [1, 2, 1] / 4 horizontally then vertically
    h = 0.25 * p[:, :-2] + 0.5 * p[:, 1:-1] + 0.25 * p[:, 2:]
    return 0.25 * h[:-2, :] + 0.5 * h[1:-1, :] + 0.25 * h[2:, :]


def ink_to_orientation_7ch(ink: np.ndarray) -> np.ndarray:
    """Convert a crisp 2D font grayscale strip [H, W] into [7, H, W] matching online rasterizer.

    Ch 0 = ink
    Ch 1..4 = undirected 4-orientation (0°, 45°, 90°, 135°) via 3x3 Structure Tensor
    Ch 5..6 = 0 (static fonts have no signed stroke direction)
    """
    h, w = ink.shape
    out = np.zeros((V4_CHANNELS, h, w), dtype=np.float32)
    out[0] = ink

    # 3x3 Sobel gradients
    p = np.pad(ink, 1, mode="constant", constant_values=0.0)
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    )
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    )

    # Smooth Structure Tensor fills stroke interior cleanly with exact local tangent direction
    jxx = _box3(gx * gx)
    jyy = _box3(gy * gy)
    jxy = _box3(gx * gy)

    # Principal gradient angle -> perpendicular stroke tangent angle in [0, pi)
    phi_grad = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    theta = (phi_grad + 0.5 * math.pi) % math.pi

    trace = jxx + jyy
    aniso = np.sqrt(np.maximum(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
    coh = np.clip(aniso / np.maximum(trace, 1e-6), 0.0, 1.0)

    # Vectorized 4-bin linear tent weights
    pos = theta * (4.0 / math.pi)
    k0 = np.floor(pos).astype(np.int32) & 3
    k1 = (k0 + 1) & 3
    frac = (pos - np.floor(pos)).astype(np.float32)

    # At crossings/endpoints where coherence is low, blend smoothly toward uniform 0.35 across bins
    # (mirrors max-pooled crossings where multiple orientations activate simultaneously)
    w_orient = np.zeros((4, h, w), dtype=np.float32)
    for b in range(4):
        wb = np.where(k0 == b, 1.0 - frac, 0.0) + np.where(k1 == b, frac, 0.0)
        w_orient[b] = coh * wb + (1.0 - coh) * 0.35

    for b in range(4):
        out[1 + b] = np.clip(w_orient[b] * ink, 0.0, 1.0)

    return out


def is_single_char_candidate(strokes: Sequence[np.ndarray]) -> bool:
    """Detect whether raw strokes represent a single compact character (eligible for ARAN + 2D Head)."""
    clean = [np.asarray(s, dtype=np.float32)[:, :2] for s in strokes if len(s) >= 1]
    if not clean:
        return True
    all_pts = np.concatenate(clean, axis=0)
    span_x = float(all_pts[:, 0].max() - all_pts[:, 0].min())
    span_y = max(float(all_pts[:, 1].max() - all_pts[:, 1].min()), 1e-4)
    aspect = span_x / span_y
    if len(clean) == 1:
        return True
    if aspect > 2.15:
        return False
    # If horizontally disjoint clusters exist AND total aspect > 1.35, treat as multi-char
    if aspect > 1.35 and _has_disjoint_horizontal_clusters(clean):
        return False
    return True


def normalize_strokes_aran(
    strokes: Sequence[np.ndarray],
    height: int = RASTER_HEIGHT,
    min_width: int = RASTER_MIN_WIDTH,
    max_width: int = RASTER_MAX_WIDTH,
    pad_y: float = RASTER_PAD_Y,
    pad_x: float = RASTER_PAD_X,
    detrend: bool = True,
    upsample_sparse: bool = True,
    force_single_aran: bool | None = None,
) -> tuple[list[np.ndarray], int, bool]:
    """Normalize strokes with ARAN (single char) or detrended isotropic scaling (multi-char).

    Returns (pixel_strokes, canvas_width, is_single).
    """
    clean: list[np.ndarray] = []
    for st in strokes:
        arr = np.asarray(st, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] >= 1 and arr.shape[1] >= 2:
            clean.append(arr[:, :2].copy())
    if not clean:
        return [], min_width, True

    all_pts = np.concatenate(clean, axis=0)
    x_min, x_max = float(all_pts[:, 0].min()), float(all_pts[:, 0].max())
    y_min, y_max = float(all_pts[:, 1].min()), float(all_pts[:, 1].max())
    span_x = x_max - x_min
    span_y = y_max - y_min
    aspect = span_x / max(span_y, 1e-4)

    is_single = force_single_aran if force_single_aran is not None else is_single_char_candidate(clean)
    active_h = float(height) - 2.0 * pad_y

    if is_single:
        # ARAN (Aspect-Ratio Adaptive Normalization): r_new = sqrt(r_orig)
        if span_x < 1e-3 and span_y < 1e-3:
            scale_x = scale_y = 1.0
            canvas_w = min_width
        else:
            r_orig = max(span_x, 1e-3) / max(span_y, 1e-3)
            if r_orig > 2.2:
                # Flat horizontal glyph ('一', 'ー', '二', '='): fit width ~40px, preserve flatness via sqrt
                r_new = min(4.0, math.sqrt(r_orig))
                target_w = active_h
                target_h = max(4.0, active_h / r_new)
                scale_x = target_w / max(span_x, 1e-4)
                scale_y = target_h / max(span_y, 1e-4)
                canvas_w = min_width
            elif r_orig >= 1.0:
                # Normal to wide single char (e.g. Kazuma's 1.62x '飛' -> 1.27x!)
                r_new = min(1.45, math.sqrt(r_orig))
                target_h = active_h
                target_w = active_h * r_new
                scale_x = target_w / max(span_x, 1e-4)
                scale_y = target_h / max(span_y, 1e-4)
                raw_w = max(float(min_width), target_w + 2.0 * pad_x)
                canvas_w = int(math.ceil(raw_w / 8.0) * 8)
                canvas_w = max(min_width, min(72, canvas_w))
            else:
                # Tall/narrow single char (e.g. '1', '|', 'い'): preserve narrowness via sqrt
                r_new = max(0.35, math.sqrt(r_orig))
                target_h = active_h
                target_w = active_h * r_new
                scale_x = target_w / max(span_x, 1e-4)
                scale_y = target_h / max(span_y, 1e-4)
                canvas_w = min_width
    else:
        # Multi-character horizontal line: baseline detrend + isotropic scaling
        if detrend and aspect > 1.75 and len(clean) >= 3 and _has_disjoint_horizontal_clusters(clean):
            clean = _detrend_baseline(clean)
            all_pts = np.concatenate(clean, axis=0)
            x_min, x_max = float(all_pts[:, 0].min()), float(all_pts[:, 0].max())
            y_min, y_max = float(all_pts[:, 1].min()), float(all_pts[:, 1].max())
            span_x = x_max - x_min
            span_y = y_max - y_min

        if len(all_pts) >= 24:
            y_lo = float(np.percentile(all_pts[:, 1], 1.5))
            y_hi = float(np.percentile(all_pts[:, 1], 98.5))
            h_span = max(y_hi - y_lo, 0.85 * span_y, 1e-3)
        else:
            h_span = max(span_y, 1e-3)

        scale = active_h / h_span
        ink_w = span_x * scale
        raw_w = max(float(min_width), ink_w + 2.0 * pad_x)
        if raw_w > float(max_width):
            scale *= (float(max_width) - 2.0 * pad_x) / max(ink_w, 1e-4)
            canvas_w = max_width
        else:
            canvas_w = int(math.ceil(raw_w / 8.0) * 8)
            canvas_w = max(min_width, min(max_width, canvas_w))
        scale_x = scale_y = scale

    x_mid = 0.5 * (x_min + x_max)
    y_mid = 0.5 * (y_min + y_max)

    pix_strokes: list[np.ndarray] = []
    for st in clean:
        p = np.empty_like(st, dtype=np.float32)
        p[:, 0] = (st[:, 0] - x_mid) * scale_x + 0.5 * canvas_w
        p[:, 1] = (st[:, 1] - y_mid) * scale_y + 0.5 * height
        if upsample_sparse:
            p = _upsample_sparse_smooth_stroke(p)
        pix_strokes.append(p)

    return pix_strokes, canvas_w, is_single


def rasterize_pixel_strokes_v4(
    pix_strokes: Sequence[np.ndarray],
    canvas_w: int,
    height: int = RASTER_HEIGHT,
    radius: float = DEFAULT_STROKE_RADIUS,
    include_signed_dir: bool = True,
) -> np.ndarray:
    """Rasterize pixel-space strokes into [7, 48, W] crossing-safe orientation feature map."""
    canvas = np.zeros((V4_CHANNELS, height, canvas_w), dtype=np.float32)
    ink = canvas[0]
    o0, o45, o90, o135 = canvas[1], canvas[2], canvas[3], canvas[4]
    dx_map, dy_map = canvas[5], canvas[6]

    r_pad = radius + 0.5
    margin = int(math.ceil(r_pad)) + 1

    for st in pix_strokes:
        n = len(st)
        if n == 0:
            continue
        if n == 1:
            u0, v0 = float(st[0, 0]), float(st[0, 1])
            x0 = max(0, int(math.floor(u0)) - margin)
            x1 = min(canvas_w - 1, int(math.ceil(u0)) + margin)
            y0 = max(0, int(math.floor(v0)) - margin)
            y1 = min(height - 1, int(math.ceil(v0)) + margin)
            if x0 > x1 or y0 > y1:
                continue
            xs = np.arange(x0, x1 + 1, dtype=np.float32)[None, :] + 0.5
            ys = np.arange(y0, y1 + 1, dtype=np.float32)[:, None] + 0.5
            alpha = np.clip(r_pad - np.hypot(xs - u0, ys - v0), 0.0, 1.0)
            sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))
            ink[sl] = np.maximum(ink[sl], alpha)
            for ch_o in (o0, o45, o90, o135):
                ch_o[sl] = np.maximum(ch_o[sl], 0.35 * alpha)
            continue

        for i in range(n - 1):
            ax, ay = float(st[i, 0]), float(st[i, 1])
            bx, by = float(st[i + 1, 0]), float(st[i + 1, 1])
            vx, vy = bx - ax, by - ay
            seg_len2 = vx * vx + vy * vy

            x0 = max(0, int(math.floor(min(ax, bx))) - margin)
            x1 = min(canvas_w - 1, int(math.ceil(max(ax, bx))) + margin)
            y0 = max(0, int(math.floor(min(ay, by))) - margin)
            y1 = min(height - 1, int(math.ceil(max(ay, by))) + margin)
            if x0 > x1 or y0 > y1:
                continue

            xs = np.arange(x0, x1 + 1, dtype=np.float32)[None, :] + 0.5
            ys = np.arange(y0, y1 + 1, dtype=np.float32)[:, None] + 0.5

            if seg_len2 <= 1e-8:
                dist = np.hypot(xs - ax, ys - ay)
                ux, uy = 0.0, 0.0
                w0 = w45 = w90 = w135 = 0.35
            else:
                inv_len2 = 1.0 / seg_len2
                t = np.clip(((xs - ax) * vx + (ys - ay) * vy) * inv_len2, 0.0, 1.0)
                dist = np.hypot(xs - (ax + t * vx), ys - (ay + t * vy))
                inv_len = math.sqrt(inv_len2)
                ux, uy = vx * inv_len, vy * inv_len
                w0, w45, w90, w135 = _orient4_weights_scalar(ux, uy)

            alpha = np.clip(r_pad - dist, 0.0, 1.0)
            sl = (slice(y0, y1 + 1), slice(x0, x1 + 1))

            # Crossing-safe MAX pooling per orientation channel!
            if w0 > 0.0:
                o0[sl] = np.maximum(o0[sl], w0 * alpha)
            if w45 > 0.0:
                o45[sl] = np.maximum(o45[sl], w45 * alpha)
            if w90 > 0.0:
                o90[sl] = np.maximum(o90[sl], w90 * alpha)
            if w135 > 0.0:
                o135[sl] = np.maximum(o135[sl], w135 * alpha)

            ink_patch = ink[sl]
            mask = alpha > ink_patch
            if np.any(mask):
                ink_patch[mask] = alpha[mask]
                if include_signed_dir:
                    dx_patch = dx_map[sl]
                    dy_patch = dy_map[sl]
                    dx_patch[mask] = ux * alpha[mask]
                    dy_patch[mask] = uy * alpha[mask]

    return canvas


def rasterize_strokes_v4(
    strokes: Sequence[np.ndarray],
    height: int = RASTER_HEIGHT,
    min_width: int = RASTER_MIN_WIDTH,
    max_width: int = RASTER_MAX_WIDTH,
    radius: float = DEFAULT_STROKE_RADIUS,
    include_signed_dir: bool = True,
    detrend: bool = True,
    upsample_sparse: bool = True,
    force_single_aran: bool | None = None,
) -> tuple[np.ndarray, bool]:
    """End-to-end V4 rasterization returning ([7, 48, W], is_single)."""
    pix_strokes, canvas_w, is_single = normalize_strokes_aran(
        strokes,
        height=height,
        min_width=min_width,
        max_width=max_width,
        detrend=detrend,
        upsample_sparse=upsample_sparse,
        force_single_aran=force_single_aran,
    )
    if not pix_strokes:
        return np.zeros((V4_CHANNELS, height, min_width), dtype=np.float32), True
    feat = rasterize_pixel_strokes_v4(
        pix_strokes,
        canvas_w=canvas_w,
        height=height,
        radius=radius,
        include_signed_dir=include_signed_dir,
    )
    return feat, is_single
