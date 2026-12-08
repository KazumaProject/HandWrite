"""Pillar 1: Differentiable Stroke-to-Font Neural Alignment (StrokeAligner).

Fits canonical online strokes (GlyphWiki KAGE + canonical kana/ASCII) onto
diverse SIL OFL 1.1 Japanese handwritten / brush / pen fonts using PyTorch
(MPS / CUDA / CPU) coarse-to-fine differentiable optimization.

This automatically extracts dozens of genuinely distinct human handwriting styles
WITH exact stroke order and stroke count, eliminating single-writer bias while
remaining 100% Apache-2.0 / SIL OFL clean.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt

from data_pipeline.fetch_fonts import read_ttf_cmap
from data_pipeline.glyphwiki_parser import resample_polyline


def render_font_glyph(
    ch: str,
    font: ImageFont.FreeTypeFont,
    size: int = 64,
    pad: int = 6,
) -> np.ndarray | None:
    """Render a character into a normalized [size, size] float32 ink mask in [0, 1].

    Preserves the glyph's relative position/aspect ratio inside the em-square so small
    kana (っ, ゃ) and punctuation (。, 、, ー) keep their authentic vertical placement.
    """
    canvas = Image.new("L", (size * 2, size * 2), 0)
    draw = ImageDraw.Draw(canvas)
    # Draw anchored at center of oversized canvas to avoid clipping tall/wide brush strokes
    draw.text((size, size), ch, fill=255, font=font, anchor="mm")
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    if arr.max() < 0.2:
        return None

    # Crop central [size, size] window around the em-box center, expanding only if clipped
    ys, xs = np.where(arr > 0.2)
    cy_em, cx_em = size, size
    half = size // 2
    min_y, max_y = int(ys.min()), int(ys.max())
    min_x, max_x = int(xs.min()), int(xs.max())
    span = max(
        size - 2 * pad,
        2 * max(abs(min_y - cy_em), abs(max_y - cy_em)) + 4,
        2 * max(abs(min_x - cx_em), abs(max_x - cx_em)) + 4,
    )
    half_crop = min(size, int(math.ceil(span / 2.0)))
    cropped = canvas.crop(
        (cx_em - half_crop, cy_em - half_crop, cx_em + half_crop, cy_em + half_crop)
    )
    resized = cropped.resize((size, size), Image.Resampling.BILINEAR)
    out = np.asarray(resized, dtype=np.float32) / 255.0
    if out.max() < 0.2:
        return None
    return out


def compute_glyph_targets(
    mask: np.ndarray,
    max_ink_points: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute signed distance field (EDT) and sampled target ink coordinates in [0, 1]^2."""
    size = mask.shape[0]
    binary = mask > 0.25
    # Distance to nearest ink pixel, normalized to [0, 1] grid units
    dist = distance_transform_edt(~binary).astype(np.float32) / float(size)

    ys, xs = np.where(binary)
    if len(xs) == 0:
        pts = np.zeros((1, 2), dtype=np.float32)
    else:
        pts = np.stack([(xs + 0.5) / size, (ys + 0.5) / size], axis=1).astype(np.float32)
        if len(pts) > max_ink_points:
            idx = np.linspace(0, len(pts) - 1, max_ink_points, dtype=np.int64)
            pts = pts[idx]
    return dist, pts


def _make_basis(max_pts: int, num_modes: int, device: torch.device) -> torch.Tensor:
    """Create smooth low-frequency basis [num_modes, max_pts] for stroke deformation.

    Modes:
      0: constant shift (1)
      1: linear tilt/stretch (2u - 1)
      2: quadratic arch (cos(pi * u))
      3: cubic S-bend (cos(2 * pi * u))
    """
    u = torch.linspace(0.0, 1.0, max_pts, device=device)
    modes = [
        torch.ones_like(u),
        2.0 * u - 1.0,
        torch.cos(math.pi * u),
        torch.cos(2.0 * math.pi * u),
    ]
    return torch.stack(modes[:num_modes], dim=0)  # [M, P]


def _bilinear_sample_2d(field: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """MPS/CUDA/CPU-safe differentiable bilinear sampling of field [B, H, W] at pts [B, N, 2] in [0, 1]."""
    B, H, W = field.shape
    x = pts[..., 0].clamp(0.0, 1.0) * (W - 1)
    y = pts[..., 1].clamp(0.0, 1.0) * (H - 1)
    x0 = x.floor().long().clamp(0, W - 2)
    y0 = y.floor().long().clamp(0, H - 2)
    x1 = x0 + 1
    y1 = y0 + 1
    wx = (x - x0.float()).clamp(0.0, 1.0)
    wy = (y - y0.float()).clamp(0.0, 1.0)

    flat = field.reshape(B, H * W)
    v00 = flat.gather(1, y0 * W + x0)
    v01 = flat.gather(1, y0 * W + x1)
    v10 = flat.gather(1, y1 * W + x0)
    v11 = flat.gather(1, y1 * W + x1)
    return (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy) + (v10 * (1.0 - wx) + v11 * wx) * wy


def _soft_rasterize(
    pts: torch.Tensor,
    valid_mask: torch.Tensor,
    grid_size: int = 32,
    sigma: float = 0.032,
) -> torch.Tensor:
    """Differentiable Gaussian soft-rasterizer: pts [B, N, 2] -> [B, grid_size, grid_size]."""
    B, N, _ = pts.shape
    device = pts.device
    coords = torch.linspace(0.5 / grid_size, 1.0 - 0.5 / grid_size, grid_size, device=device)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    grid = torch.stack([gx, gy], dim=-1).reshape(1, grid_size * grid_size, 2)  # [1, G, 2]

    # Squared distance [B, G, N]
    diff = grid.unsqueeze(2) - pts.unsqueeze(1)  # [B, G, N, 2]
    d2 = (diff * diff).sum(dim=-1)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    vals = torch.exp(-d2 * inv_2s2) * valid_mask.unsqueeze(1)  # [B, G, N]
    # Smooth max approximation via clamped sum (fast & stable gradients)
    img = 1.0 - torch.exp(-vals.sum(dim=-1) * 1.4)
    return img.reshape(B, grid_size, grid_size)


def align_batch_to_fonts(
    base_strokes_batch: list[list[np.ndarray]],
    target_masks: list[np.ndarray],
    device: torch.device,
    steps: int = 75,
    lr: float = 0.03,
    num_modes: int = 4,
    pts_per_stroke: int = 12,
) -> tuple[list[list[np.ndarray]], list[float]]:
    """Differentiably fit a batch of canonical stroke sets onto target font masks.

    Returns (aligned_strokes_batch, iou_scores).
    """
    B = len(base_strokes_batch)
    if B == 0:
        return [], []

    max_s = max(len(sts) for sts in base_strokes_batch)
    P = pts_per_stroke

    # Resample every stroke to fixed P points for dense batched GPU optimization
    base_tensor = np.zeros((B, max_s, P, 2), dtype=np.float32)
    stroke_mask = np.zeros((B, max_s), dtype=np.float32)
    for b, sts in enumerate(base_strokes_batch):
        for s_idx, st in enumerate(sts):
            stroke_mask[b, s_idx] = 1.0
            if len(st) == P:
                base_tensor[b, s_idx] = st
            else:
                idx = np.linspace(0.0, len(st) - 1, P)
                lo = np.floor(idx).astype(np.int64)
                hi = np.minimum(lo + 1, len(st) - 1)
                frac = (idx - lo)[:, None].astype(np.float32)
                base_tensor[b, s_idx] = st[lo] * (1.0 - frac) + st[hi] * frac

    # Prepare target fields on device
    dists = []
    ink_pts_list = []
    max_ink = 192
    for m in target_masks:
        d, q = compute_glyph_targets(m, max_ink_points=max_ink)
        dists.append(d)
        ink_pts_list.append(q)

    max_q = max(len(q) for q in ink_pts_list)
    q_arr = np.zeros((B, max_q, 2), dtype=np.float32)
    q_mask = np.zeros((B, max_q), dtype=np.float32)
    for b, q in enumerate(ink_pts_list):
        q_arr[b, : len(q)] = q
        q_mask[b, : len(q)] = 1.0

    base_t = torch.from_numpy(base_tensor).to(device)  # [B, S, P, 2]
    smask_t = torch.from_numpy(stroke_mask).to(device)  # [B, S]
    pmask_t = smask_t.unsqueeze(-1).expand(B, max_s, P).reshape(B, max_s * P)  # [B, S*P]
    dist_t = torch.from_numpy(np.stack(dists, axis=0)).unsqueeze(1).to(device)  # [B, 1, H, W]
    q_t = torch.from_numpy(q_arr).to(device)  # [B, Q, 2]
    qmask_t = torch.from_numpy(q_mask).to(device)  # [B, Q]
    mask_t = torch.from_numpy(np.stack(target_masks, axis=0)).unsqueeze(1).to(device)  # [B, 1, 64, 64]
    mask_32 = F.avg_pool2d(mask_t, kernel_size=2, stride=2).squeeze(1)  # [B, 32, 32]

    basis = _make_basis(P, num_modes, device)  # [M, P]

    # Hierarchical parameters:
    # 1) Global affine per glyph: tx, ty, log_sx, log_sy, shear, rot
    aff = torch.zeros((B, 6), device=device, requires_grad=True)
    # 2) Low-frequency per-stroke deformation coefficients: [B, S, M, 2]
    coeffs = torch.zeros((B, max_s, num_modes, 2), device=device, requires_grad=True)

    opt = torch.optim.Adam([
        {"params": [aff], "lr": lr},
        {"params": [coeffs], "lr": lr * 0.65},
    ])

    # Precompute canonical centers per glyph
    valid_cnt = pmask_t.sum(dim=1, keepdim=True).clamp(min=1.0)
    base_flat = base_t.reshape(B, max_s * P, 2)
    center = (base_flat * pmask_t.unsqueeze(-1)).sum(dim=1, keepdim=True) / valid_cnt.unsqueeze(-1)
    center_4d = center.unsqueeze(1)  # [B, 1, 1, 2]

    for step in range(steps):
        opt.zero_grad(set_to_none=True)

        # Global affine
        tx = aff[:, 0].clamp(-0.22, 0.22)
        ty = aff[:, 1].clamp(-0.22, 0.22)
        sx = torch.exp(aff[:, 2].clamp(-0.45, 0.45))
        sy = torch.exp(aff[:, 3].clamp(-0.45, 0.45))
        sh = aff[:, 4].clamp(-0.30, 0.30)
        ang = aff[:, 5].clamp(-0.28, 0.28)
        ca, sa = torch.cos(ang), torch.sin(ang)

        rel = base_t - center_4d  # [B, S, P, 2]
        rx = rel[..., 0] * sx[:, None, None] + rel[..., 1] * sh[:, None, None]
        ry = rel[..., 1] * sy[:, None, None]
        gx = rx * ca[:, None, None] - ry * sa[:, None, None] + center_4d[..., 0] + tx[:, None, None]
        gy = rx * sa[:, None, None] + ry * ca[:, None, None] + center_4d[..., 1] + ty[:, None, None]
        warped = torch.stack([gx, gy], dim=-1)

        # Local smooth per-stroke offsets (activated after 15 coarse steps)
        if step >= 15:
            # coeffs: [B, S, M, 2], basis: [M, P] -> delta: [B, S, P, 2]
            delta = torch.einsum("bsmd,mp->bspd", coeffs, basis)
            warped = warped + delta

        pts_flat = warped.reshape(B, max_s * P, 2)

        # 1. Forward attraction via distance field lookup (MPS/CUDA/CPU native)
        sampled_dist = _bilinear_sample_2d(dist_t.squeeze(1), pts_flat)  # [B, N]
        loss_fwd = ((sampled_dist * pmask_t).sum(dim=1) / valid_cnt.squeeze(1)).mean()

        # 2. Reverse Chamfer coverage: every target ink pixel pulls nearest stroke point
        # [B, Q, N]
        dmat = torch.cdist(q_t, pts_flat, p=2)
        dmat = dmat + (1.0 - pmask_t).unsqueeze(1) * 10.0
        min_d_q = dmat.min(dim=-1).values  # [B, Q]
        q_cnt = qmask_t.sum(dim=1).clamp(min=1.0)
        loss_rev = ((min_d_q * qmask_t).sum(dim=1) / q_cnt).mean()

        # 3. Soft-rasterizer overlap loss (every 2 steps to save compute)
        if step % 2 == 0 or step == steps - 1:
            pred_32 = _soft_rasterize(pts_flat, pmask_t, grid_size=32, sigma=0.032)
            inter = (pred_32 * mask_32).sum(dim=(1, 2))
            union = (pred_32 + mask_32 - pred_32 * mask_32).sum(dim=(1, 2)).clamp(min=1e-4)
            loss_iou = (1.0 - inter / union).mean()
        else:
            loss_iou = torch.tensor(0.0, device=device)

        # 4. Regularization: keep strokes faithful to topology & prevent extreme drift
        mode_weights = torch.tensor([0.50, 1.10, 2.20, 3.60], device=device)[:num_modes]
        loss_reg_local = (
            ((coeffs * coeffs) * mode_weights[None, None, :, None] * smask_t[:, :, None, None])
            .sum(dim=(1, 2, 3))
            / smask_t.sum(dim=1).clamp(min=1.0)
        ).mean()
        loss_reg_aff = (aff * aff).mean()

        loss = (
            3.0 * loss_fwd
            + 2.2 * loss_rev
            + 0.45 * loss_iou
            + 3.0 * loss_reg_local
            + 0.10 * loss_reg_aff
        )
        loss.backward()
        opt.step()

    # Final forward pass to extract aligned strokes & IoU quality metric
    with torch.no_grad():
        tx = aff[:, 0].clamp(-0.22, 0.22)
        ty = aff[:, 1].clamp(-0.22, 0.22)
        sx = torch.exp(aff[:, 2].clamp(-0.45, 0.45))
        sy = torch.exp(aff[:, 3].clamp(-0.45, 0.45))
        sh = aff[:, 4].clamp(-0.30, 0.30)
        ang = aff[:, 5].clamp(-0.28, 0.28)
        ca, sa = torch.cos(ang), torch.sin(ang)

        rel = base_t - center_4d
        rx = rel[..., 0] * sx[:, None, None] + rel[..., 1] * sh[:, None, None]
        ry = rel[..., 1] * sy[:, None, None]
        gx = rx * ca[:, None, None] - ry * sa[:, None, None] + center_4d[..., 0] + tx[:, None, None]
        gy = rx * sa[:, None, None] + ry * ca[:, None, None] + center_4d[..., 1] + ty[:, None, None]
        warped = torch.stack([gx, gy], dim=-1) + torch.einsum("bsmd,mp->bspd", coeffs, basis)
        pts_flat = warped.reshape(B, max_s * P, 2)

        pred_32 = _soft_rasterize(pts_flat, pmask_t, grid_size=32, sigma=0.036)
        inter = (pred_32 * mask_32).sum(dim=(1, 2))
        union = (pred_32 + mask_32 - pred_32 * mask_32).sum(dim=(1, 2)).clamp(min=1e-4)
        ious = (inter / union).cpu().tolist()
        warped_np = warped.cpu().numpy()

    aligned_batch: list[list[np.ndarray]] = []
    for b, sts in enumerate(base_strokes_batch):
        char_strokes = []
        for s_idx in range(len(sts)):
            st_pts = np.clip(warped_np[b, s_idx], -0.1, 1.1).astype(np.float32)
            char_strokes.append(resample_polyline(st_pts, step=0.045, min_points=3))
        aligned_batch.append(char_strokes)

    return aligned_batch, ious


def select_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_font_alignment(
    base_strokes_path: Path,
    font_manifest_path: Path,
    output_dir: Path,
    font_ids: list[str] | None = None,
    exclude_font_ids: list[str] | None = None,
    chars_subset: list[str] | None = None,
    batch_size: int = 128,
    steps: int = 75,
    min_iou: float = 0.20,
    device_name: str = "auto",
) -> dict:
    """Align base strokes onto each font in font_manifest.json and save per-font JSON banks."""
    device = select_device(device_name)
    base_data = json.loads(base_strokes_path.read_text(encoding="utf-8"))["chars"]
    manifest = json.loads(font_manifest_path.read_text(encoding="utf-8"))["fonts"]
    if font_ids:
        manifest = [f for f in manifest if f["id"] in set(font_ids)]
    if exclude_font_ids:
        excl = set(exclude_font_ids)
        manifest = [f for f in manifest if f["id"] not in excl]

    target_chars = chars_subset if chars_subset is not None else list(base_data.keys())
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}

    for finfo in manifest:
        fid = finfo["id"]
        fpath = Path(finfo["file"])
        if not fpath.is_file():
            continue
        out_file = output_dir / f"aligned_{fid}.json"
        if out_file.is_file() and out_file.stat().st_size > 10_000:
            prev = json.loads(out_file.read_text(encoding="utf-8"))
            summary[fid] = {
                "accepted": prev.get("accepted", 0),
                "attempted": prev.get("attempted", 0),
                "mean_iou": prev.get("mean_iou", 0.0),
            }
            print(f"[Skip cached] {fid:18s}: {summary[fid]['accepted']}/{summary[fid]['attempted']}")
            continue
        cmap = read_ttf_cmap(fpath)
        font = ImageFont.truetype(str(fpath), size=48)

        items_ch: list[str] = []
        items_st: list[list[np.ndarray]] = []
        items_mask: list[np.ndarray] = []

        for ch in target_chars:
            if ord(ch) not in cmap or ch not in base_data:
                continue
            mask = render_font_glyph(ch, font, size=64)
            if mask is None:
                continue
            sts = [np.array(st, dtype=np.float32) for st in base_data[ch]["strokes"]]
            items_ch.append(ch)
            items_st.append(sts)
            items_mask.append(mask)

        aligned_out: dict[str, dict] = {}
        accepted = 0
        iou_sum = 0.0

        for start in range(0, len(items_ch), batch_size):
            end = min(start + batch_size, len(items_ch))
            res_st, ious = align_batch_to_fonts(
                items_st[start:end],
                items_mask[start:end],
                device=device,
                steps=steps,
            )
            for ch, sts, iou in zip(items_ch[start:end], res_st, ious):
                if iou >= min_iou:
                    accepted += 1
                    iou_sum += iou
                    aligned_out[ch] = {
                        "iou": round(float(iou), 4),
                        "strokes": [
                            [[round(float(x), 4), round(float(y), 4)] for x, y in st]
                            for st in sts
                        ],
                    }

        out_file = output_dir / f"aligned_{fid}.json"
        out_file.write_text(
            json.dumps(
                {
                    "font_id": fid,
                    "style": finfo["style"],
                    "license": finfo["license"],
                    "accepted": accepted,
                    "attempted": len(items_ch),
                    "mean_iou": round(iou_sum / max(1, accepted), 4),
                    "chars": aligned_out,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        summary[fid] = {
            "accepted": accepted,
            "attempted": len(items_ch),
            "mean_iou": round(iou_sum / max(1, accepted), 4),
        }
        print(
            f"[Aligned] {fid:18s} ({device}): {accepted:4d}/{len(items_ch):4d} "
            f"mean_iou={summary[fid]['mean_iou']:.3f}"
        )

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Differentiable Stroke-to-Font Alignment")
    parser.add_argument("--base", type=Path, default=Path("data/processed/base_strokes_v1.json"))
    parser.add_argument("--fonts", type=Path, default=Path("data/fonts/font_manifest.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/aligned_fonts"))
    parser.add_argument("--font-ids", nargs="*", default=None)
    parser.add_argument("--exclude-font-ids", nargs="*", default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=75)
    parser.add_argument("--min-iou", type=float, default=0.28)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    run_font_alignment(
        base_strokes_path=args.base,
        font_manifest_path=args.fonts,
        output_dir=args.out_dir,
        font_ids=args.font_ids,
        exclude_font_ids=args.exclude_font_ids,
        batch_size=args.batch_size,
        steps=args.steps,
        min_iou=args.min_iou,
        device_name=args.device,
    )
