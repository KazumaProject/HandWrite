"""V3 3-channel anti-aliased 2D stroke rasterizer (Python reference for C++17 parity).

Converts raw online handwriting strokes into a [3, 48, W] float32 tensor:
  - Channel 0: Anti-aliased ink intensity in [0, 1]
  - Channel 1: Unit stroke tangent dx * ink in [-1, 1] (0 on background / static fonts)
  - Channel 2: Unit stroke tangent dy * ink in [-1, 1] (0 on background / static fonts)

Key properties:
  1. 100% invariant to polyline point density (2 endpoints vs 200 collinear points render identically).
  2. Automatic baseline detrending for sloped horizontal multi-character lines.
  3. Corner-preserving Catmull-Rom upsampling for coarse 60Hz mouse/trackpad strokes.
  4. Width W is a multiple of 8 in [48, 512], matching the SumireVisualCRNN (SHW2) W/4 stride.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

RASTER_HEIGHT = 48
RASTER_MIN_WIDTH = 48
RASTER_MAX_WIDTH = 512
RASTER_PAD_Y = 4.0
RASTER_PAD_X = 6.0
DEFAULT_STROKE_RADIUS = 1.25


def _catmull_rom_point(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    t: float,
) -> np.ndarray:
    """Standard uniform Catmull-Rom spline point between p1 and p2 for t in [0, 1]."""
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def _upsample_sparse_smooth_stroke(pts: np.ndarray) -> np.ndarray:
    """Corner-preserving Catmull-Rom upsampling on sparse obtuse pixel-space segments.

    Prevents coarse 60Hz mouse curves (e.g. 9-point 'め') from polygonizing while keeping
    sharp corners (turning angle >= 75 deg) strictly intact.
    """
    n = len(pts)
    if n < 3:
        return pts

    cos_thresh = 0.258819  # cos(75 deg)
    out: list[np.ndarray] = [pts[0]]

    # Precompute unit directions for each segment
    diffs = pts[1:] - pts[:-1]
    lens = np.linalg.norm(diffs, axis=1)
    dirs = np.zeros_like(diffs)
    valid = lens > 1e-5
    dirs[valid] = diffs[valid] / lens[valid, None]

    for i in range(n - 1):
        seg_len = float(lens[i])
        if seg_len <= 5.0 or not valid[i]:
            out.append(pts[i + 1])
            continue

        smooth_start = True
        if i > 0 and valid[i - 1]:
            cos_a = float(np.dot(dirs[i - 1], dirs[i]))
            if cos_a <= cos_thresh:
                smooth_start = False

        smooth_end = True
        if i + 1 < n - 1 and valid[i + 1]:
            cos_b = float(np.dot(dirs[i], dirs[i + 1]))
            if cos_b <= cos_thresh:
                smooth_end = False

        if smooth_start and smooth_end and (i > 0 or i + 1 < n - 1):
            p0 = pts[i - 1] if i > 0 else (2.0 * pts[i] - pts[i + 1])
            p1 = pts[i]
            p2 = pts[i + 1]
            p3 = pts[i + 2] if (i + 2) < n else (2.0 * pts[i + 1] - pts[i])
            n_sub = max(2, min(8, int(math.ceil(seg_len / 2.5))))
            for s in range(1, n_sub):
                out.append(_catmull_rom_point(p0, p1, p2, p3, s / n_sub))
        out.append(pts[i + 1])

    return np.asarray(out, dtype=np.float32)


def _detrend_baseline(strokes: list[np.ndarray]) -> list[np.ndarray]:
    """Remove linear baseline tilt on horizontal multi-character lines (aspect > 2.2)."""
    mids_x: list[float] = []
    mids_y: list[float] = []
    weights: list[float] = []

    for st in strokes:
        if len(st) == 1:
            mids_x.append(float(st[0, 0]))
            mids_y.append(float(st[0, 1]))
            weights.append(1e-3)
        else:
            d = st[1:] - st[:-1]
            ls = np.linalg.norm(d, axis=1)
            mids = 0.5 * (st[1:] + st[:-1])
            for m, w in zip(mids, ls):
                mids_x.append(float(m[0]))
                mids_y.append(float(m[1]))
                weights.append(max(float(w), 1e-4))

    w_arr = np.asarray(weights, dtype=np.float64)
    x_arr = np.asarray(mids_x, dtype=np.float64)
    y_arr = np.asarray(mids_y, dtype=np.float64)
    w_sum = float(w_arr.sum())
    if w_sum <= 1e-9:
        return strokes

    x_mean = float((w_arr * x_arr).sum() / w_sum)
    y_mean = float((w_arr * y_arr).sum() / w_sum)
    dx = x_arr - x_mean
    dy = y_arr - y_mean
    var_x = float((w_arr * dx * dx).sum() / w_sum)
    if var_x <= 1e-8:
        return strokes

    cov_xy = float((w_arr * dx * dy).sum() / w_sum)
    slope = max(-0.45, min(0.45, cov_xy / var_x))
    if abs(slope) < 0.02:
        return strokes

    out: list[np.ndarray] = []
    for st in strokes:
        s = st.copy()
        s[:, 1] = s[:, 1] - slope * (s[:, 0] - x_mean)
        out.append(s)
    return out


def _strokes_overlap_horizontally(s1: np.ndarray, s2: np.ndarray) -> bool:
    x1_min, x1_max = float(s1[:, 0].min()), float(s1[:, 0].max())
    x2_min, x2_max = float(s2[:, 0].min()), float(s2[:, 0].max())
    inter = max(0.0, min(x1_max, x2_max) - max(x1_min, x2_min))
    union = max(1e-6, max(x1_max, x2_max) - min(x1_min, x2_min))
    return (inter / union) > 0.25


def _has_disjoint_horizontal_clusters(strokes: list[np.ndarray]) -> bool:
    """Return True if strokes form at least 2 horizontally separated clusters (multi-char line)."""
    intervals = sorted((float(s[:, 0].min()), float(s[:, 0].max())) for s in strokes)
    clusters = 1
    cur_max = intervals[0][1]
    for x0, x1 in intervals[1:]:
        if x0 > cur_max:
            clusters += 1
            cur_max = x1
        else:
            if x1 > cur_max:
                cur_max = x1
    return clusters >= 2


def normalize_strokes_to_pixels(
    strokes: Sequence[np.ndarray],
    height: int = RASTER_HEIGHT,
    min_width: int = RASTER_MIN_WIDTH,
    max_width: int = RASTER_MAX_WIDTH,
    pad_y: float = RASTER_PAD_Y,
    pad_x: float = RASTER_PAD_X,
    detrend: bool = True,
    upsample_sparse: bool = True,
) -> tuple[list[np.ndarray], int]:
    """Map raw strokes into pixel coordinates inside [0, W] x [0, H].

    Returns (pixel_strokes, canvas_width).
    """
    clean: list[np.ndarray] = []
    for st in strokes:
        arr = np.asarray(st, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] >= 1 and arr.shape[1] >= 2:
            clean.append(arr[:, :2].copy())
    if not clean:
        return [], min_width

    all_pts = np.concatenate(clean, axis=0)
    x_min, x_max = float(all_pts[:, 0].min()), float(all_pts[:, 0].max())
    y_min, y_max = float(all_pts[:, 1].min()), float(all_pts[:, 1].max())
    span_x = x_max - x_min
    span_y = y_max - y_min
    aspect = span_x / max(span_y, 1e-4)

    if detrend and aspect > 1.75 and len(clean) >= 3 and _has_disjoint_horizontal_clusters(clean):
        clean = _detrend_baseline(clean)
        all_pts = np.concatenate(clean, axis=0)
        x_min, x_max = float(all_pts[:, 0].min()), float(all_pts[:, 0].max())
        y_min, y_max = float(all_pts[:, 1].min()), float(all_pts[:, 1].max())
        span_x = x_max - x_min
        span_y = y_max - y_min

    # Robust vertical scale
    if len(all_pts) >= 24:
        y_lo = float(np.percentile(all_pts[:, 1], 1.5))
        y_hi = float(np.percentile(all_pts[:, 1], 98.5))
        h_span = max(y_hi - y_lo, 0.85 * span_y)
    else:
        h_span = span_y

    # Handle flat single-character glyphs ('一', 'ー', '二', '=', '-') without blowing up width
    is_flat_single = False
    if len(clean) == 1 and h_span < 0.35 * span_x:
        is_flat_single = True
    elif len(clean) == 2 and h_span < 0.35 * span_x and _strokes_overlap_horizontally(clean[0], clean[1]):
        is_flat_single = True

    if is_flat_single:
        scale_ref = max(h_span, 0.82 * span_x, 1e-3)
    else:
        scale_ref = max(h_span, 1e-3)
        # Prevent degenerate single-dot blowup when both spans are near zero
        if span_x < 1e-3 and span_y < 1e-3:
            scale_ref = 1.0

    active_h = float(height) - 2.0 * pad_y
    scale = active_h / scale_ref
    ink_w = span_x * scale

    raw_w = max(float(min_width), ink_w + 2.0 * pad_x)
    if raw_w > float(max_width):
        shrink = (float(max_width) - 2.0 * pad_x) / max(ink_w, 1e-4)
        scale *= shrink
        canvas_w = max_width
    else:
        canvas_w = int(math.ceil(raw_w / 8.0) * 8)
        canvas_w = max(min_width, min(max_width, canvas_w))

    x_mid = 0.5 * (x_min + x_max)
    y_mid = 0.5 * (y_min + y_max)

    pix_strokes: list[np.ndarray] = []
    for st in clean:
        p = np.empty_like(st, dtype=np.float32)
        p[:, 0] = (st[:, 0] - x_mid) * scale + 0.5 * canvas_w
        p[:, 1] = (st[:, 1] - y_mid) * scale + 0.5 * height
        if upsample_sparse:
            p = _upsample_sparse_smooth_stroke(p)
        pix_strokes.append(p)

    return pix_strokes, canvas_w


def rasterize_pixel_strokes(
    pix_strokes: Sequence[np.ndarray],
    canvas_w: int,
    height: int = RASTER_HEIGHT,
    radius: float = DEFAULT_STROKE_RADIUS,
    include_direction: bool = True,
) -> np.ndarray:
    """Anti-aliased distance-to-segment rasterization into [3, H, W] float32."""
    canvas = np.zeros((3, height, canvas_w), dtype=np.float32)
    ink = canvas[0]
    dx_map = canvas[1]
    dy_map = canvas[2]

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
            dist = np.hypot(xs - u0, ys - v0)
            alpha = np.clip(r_pad - dist, 0.0, 1.0)
            patch = ink[y0 : y1 + 1, x0 : x1 + 1]
            mask = alpha > patch
            patch[mask] = alpha[mask]
            continue

        for i in range(n - 1):
            ax, ay = float(st[i, 0]), float(st[i, 1])
            bx, by = float(st[i + 1, 0]), float(st[i + 1, 1])
            vx = bx - ax
            vy = by - ay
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
            else:
                inv_len2 = 1.0 / seg_len2
                t = np.clip(((xs - ax) * vx + (ys - ay) * vy) * inv_len2, 0.0, 1.0)
                px = ax + t * vx
                py = ay + t * vy
                dist = np.hypot(xs - px, ys - py)
                inv_len = math.sqrt(inv_len2)
                ux = vx * inv_len
                uy = vy * inv_len

            alpha = np.clip(r_pad - dist, 0.0, 1.0)
            ink_patch = ink[y0 : y1 + 1, x0 : x1 + 1]
            mask = alpha > ink_patch
            if np.any(mask):
                ink_patch[mask] = alpha[mask]
                if include_direction:
                    dx_patch = dx_map[y0 : y1 + 1, x0 : x1 + 1]
                    dy_patch = dy_map[y0 : y1 + 1, x0 : x1 + 1]
                    dx_patch[mask] = ux * alpha[mask]
                    dy_patch[mask] = uy * alpha[mask]

    return canvas


def rasterize_strokes(
    strokes: Sequence[np.ndarray],
    height: int = RASTER_HEIGHT,
    min_width: int = RASTER_MIN_WIDTH,
    max_width: int = RASTER_MAX_WIDTH,
    radius: float = DEFAULT_STROKE_RADIUS,
    include_direction: bool = True,
    detrend: bool = True,
    upsample_sparse: bool = True,
) -> np.ndarray:
    """Full end-to-end rasterization from raw strokes to [3, 48, W] float32 tensor."""
    pix_strokes, canvas_w = normalize_strokes_to_pixels(
        strokes,
        height=height,
        min_width=min_width,
        max_width=max_width,
        detrend=detrend,
        upsample_sparse=upsample_sparse,
    )
    if not pix_strokes:
        return np.zeros((3, height, min_width), dtype=np.float32)
    return rasterize_pixel_strokes(
        pix_strokes,
        canvas_w=canvas_w,
        height=height,
        radius=radius,
        include_direction=include_direction,
    )
