"""Pillar 3: Virtual Writer Generator & Biomechanical Stroke Synthesizer.

Generates infinite distinct synthetic writers from the multi-font aligned prototype
bank + canonical base strokes without relying on any single human's handwriting:
- Style interpolation across 2-3 aligned SIL OFL font prototypes
- Motor-kinematics approximation (Gaussian inertia smoothing + entry/exit overshoot)
- Cursive ligatures (連綿: connecting nearby consecutive strokes smoothly)
- Stroke-order invariance (adjacent swaps, block swaps, reverse stroke direction, minor drops)
- Per-writer consistent slant, aspect ratio, tilt, and tremor across a whole sequence
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from data_pipeline.glyphwiki_parser import resample_polyline


@dataclass
class WriterProfile:
    """Consistent writer style parameters shared across all characters in a sequence."""

    style_bank_indices: tuple[int, ...]
    style_weights: tuple[float, ...]
    slant: float              # horizontal shear [-0.20, 0.24]
    aspect_x: float           # width/height multiplier [0.78, 1.24]
    rot_rad: float            # global hand tilt [-0.14, 0.14] rad
    cursiveness: float        # probability of ligature between close strokes [0.0, 0.35]
    smooth_sigma: float       # finger inertia corner rounding [0.0, 1.4]
    overshoot: float          # stroke start/end extension [-0.04, 0.06]
    stroke_jitter: float      # per-stroke position noise [0.005, 0.035]
    elastic_amp: float        # low-frequency spatial warp amplitude [0.0, 0.045]
    swap_prob: float          # adjacent stroke order swap prob [0.0, 0.22]
    reverse_prob: float       # reverse stroke direction prob [0.0, 0.12]
    drop_minor_prob: float    # drop tiny stroke in complex kanji [0.0, 0.06]


class StrokePrototypeBank:
    """Loads canonical base strokes + any number of Pillar-1 aligned multi-font banks."""

    def __init__(
        self,
        base_strokes_path: str | Path,
        aligned_dir: str | Path | None = None,
    ) -> None:
        base_raw = json.loads(Path(base_strokes_path).read_text(encoding="utf-8"))["chars"]
        self.banks: list[dict[str, list[np.ndarray]]] = []
        self.bank_names: list[str] = []

        # Bank 0 is always the canonical base bank (100% vocab coverage)
        base_dict: dict[str, list[np.ndarray]] = {}
        for ch, entry in base_raw.items():
            base_dict[ch] = [np.array(st, dtype=np.float32) for st in entry["strokes"]]
        self.banks.append(base_dict)
        self.bank_names.append("canonical_base")

        # Load any Pillar-1 aligned font banks (e.g., aligned_klee_one.json, aligned_yomogi.json...)
        if aligned_dir is not None and Path(aligned_dir).is_dir():
            for p in sorted(Path(aligned_dir).glob("aligned_*.json")):
                payload = json.loads(p.read_text(encoding="utf-8"))
                chars_map = payload.get("chars", {})
                if not chars_map:
                    continue
                fdict: dict[str, list[np.ndarray]] = {}
                for ch, entry in chars_map.items():
                    fdict[ch] = [np.array(st, dtype=np.float32) for st in entry["strokes"]]
                self.banks.append(fdict)
                self.bank_names.append(payload.get("font_id", p.stem))

    @property
    def num_banks(self) -> int:
        return len(self.banks)

    def has_char(self, ch: str) -> bool:
        return ch in self.banks[0]

    def sample_writer(self, rng: random.Random, hard_mode: bool = False) -> WriterProfile:
        """Sample a coherent virtual writer identity."""
        if self.num_banks > 1:
            # Prefer aligned real font banks (indices 1..N-1), occasionally blending canonical
            k = rng.choice([1, 2, 2, 3])
            k = min(k, self.num_banks)
            pool = list(range(1, self.num_banks)) if rng.random() < 0.88 else list(range(self.num_banks))
            idxs = tuple(rng.sample(pool, k=min(k, len(pool))))
            raw_w = [rng.uniform(0.2, 1.0) for _ in idxs]
            s = sum(raw_w)
            weights = tuple(w / s for w in raw_w)
        else:
            idxs = (0,)
            weights = (1.0,)

        boost = 1.35 if hard_mode else 1.0
        return WriterProfile(
            style_bank_indices=idxs,
            style_weights=weights,
            slant=rng.uniform(-0.18, 0.22) * boost,
            aspect_x=rng.uniform(0.80, 1.22),
            rot_rad=math.radians(rng.uniform(-7.5, 7.5) * boost),
            cursiveness=rng.uniform(0.0, 0.28) * boost if rng.random() < 0.60 else 0.0,
            smooth_sigma=rng.uniform(0.0, 1.25) * boost,
            overshoot=rng.uniform(-0.035, 0.055),
            stroke_jitter=rng.uniform(0.008, 0.030) * boost,
            elastic_amp=rng.uniform(0.005, 0.038) * boost,
            swap_prob=(
                rng.uniform(0.18, 0.45) if hard_mode
                else (rng.uniform(0.0, 0.22) if rng.random() < 0.60 else 0.0)
            ),
            reverse_prob=(
                rng.uniform(0.08, 0.22) if hard_mode
                else (rng.uniform(0.0, 0.12) if rng.random() < 0.45 else 0.0)
            ),
            drop_minor_prob=rng.uniform(0.0, 0.05) * boost if rng.random() < 0.30 else 0.0,
        )

    def get_blended_strokes(self, ch: str, profile: WriterProfile) -> list[np.ndarray]:
        """Interpolate strokes of `ch` across the writer's chosen font style banks."""
        base = self.banks[0][ch]
        n_strokes = len(base)

        available: list[tuple[list[np.ndarray], float]] = []
        for b_idx, w in zip(profile.style_bank_indices, profile.style_weights):
            bank = self.banks[b_idx]
            if ch in bank and len(bank[ch]) == n_strokes:
                available.append((bank[ch], w))

        if not available:
            return [st.copy() for st in base]
        if len(available) == 1:
            return [st.copy() for st in available[0][0]]

        # Normalize weights & interpolate stroke-by-stroke at fixed resampling count
        w_sum = sum(w for _, w in available)
        blended: list[np.ndarray] = []
        for s_idx in range(n_strokes):
            ref_len = max(len(sts[s_idx]) for sts, _ in available)
            acc = np.zeros((ref_len, 2), dtype=np.float32)
            for sts, w in available:
                st = sts[s_idx]
                if len(st) != ref_len:
                    idx = np.linspace(0.0, len(st) - 1, ref_len)
                    lo = np.floor(idx).astype(np.int64)
                    hi = np.minimum(lo + 1, len(st) - 1)
                    frac = (idx - lo)[:, None].astype(np.float32)
                    st = st[lo] * (1.0 - frac) + st[hi] * frac
                acc += st * (w / w_sum)
            blended.append(acc)
        return blended


def _apply_overshoot(st: np.ndarray, overshoot: float) -> np.ndarray:
    """Extend or slightly trim stroke start/end along tangent direction."""
    if len(st) < 3 or abs(overshoot) < 1e-4:
        return st
    out = st.copy()
    if overshoot > 0.0:
        d0 = out[0] - out[1]
        n0 = float(np.linalg.norm(d0))
        if n0 > 1e-5:
            out[0] = out[0] + (d0 / n0) * overshoot
        d1 = out[-1] - out[-2]
        n1 = float(np.linalg.norm(d1))
        if n1 > 1e-5:
            out[-1] = out[-1] + (d1 / n1) * overshoot
    else:
        trim = min(0.2, abs(overshoot) * 2.5)
        out[0] = out[0] * (1.0 - trim) + out[1] * trim
        out[-1] = out[-1] * (1.0 - trim) + out[-2] * trim
    return out


def _connect_strokes_ligature(st_a: np.ndarray, st_b: np.ndarray, steps: int = 5) -> np.ndarray:
    """Create a smooth cursive bridge (連綿) connecting end of st_a to start of st_b."""
    p0 = st_a[-1]
    p3 = st_b[0]
    t0 = (st_a[-1] - st_a[-2]) if len(st_a) >= 2 else (p3 - p0) * 0.2
    t1 = (st_b[1] - st_b[0]) if len(st_b) >= 2 else (p3 - p0) * 0.2
    dist = float(np.linalg.norm(p3 - p0))
    scale = min(0.35 * dist, 0.08)
    n0 = float(np.linalg.norm(t0))
    n1 = float(np.linalg.norm(t1))
    p1 = p0 + (t0 / max(n0, 1e-5)) * scale
    p2 = p3 - (t1 / max(n1, 1e-5)) * scale

    t = np.linspace(0.0, 1.0, steps + 2, dtype=np.float32)[1:-1, None]
    u = 1.0 - t
    bridge = (u**3) * p0 + (3 * u**2 * t) * p1 + (3 * u * t**2) * p2 + (t**3) * p3
    return np.concatenate([st_a, bridge, st_b], axis=0)


def synthesize_char_strokes(
    bank: StrokePrototypeBank,
    ch: str,
    profile: WriterProfile,
    rng: random.Random,
    np_rng: np.random.Generator,
    allow_order_aug: bool = True,
) -> list[np.ndarray]:
    """Synthesize a single realistic handwritten character in [0, 1] x [0, 1]."""
    strokes = bank.get_blended_strokes(ch, profile)
    if not strokes:
        return []

    # 1. Optional stroke-order & direction augmentation (builds stroke-order invariance)
    is_kana = (0x3040 <= ord(ch) <= 0x30FF)
    if allow_order_aug and len(strokes) >= 2:
        # Occasional minor stroke drop ONLY on complex non-kana kanji (>= 8 strokes).
        # Never drop dakuten / handakuten strokes on kana!
        if not is_kana and len(strokes) >= 8 and profile.drop_minor_prob > 0.0:
            kept: list[np.ndarray] = []
            for st in strokes:
                arc = float(np.linalg.norm(np.diff(st, axis=0), axis=1).sum())
                if arc < 0.14 and rng.random() < profile.drop_minor_prob and len(kept) > 0:
                    continue
                kept.append(st)
            if kept:
                strokes = kept

        # Adjacent stroke swaps + occasional block/non-adjacent swaps (teaches radical reordering)
        i = 0
        while i + 1 < len(strokes):
            if rng.random() < profile.swap_prob:
                strokes[i], strokes[i + 1] = strokes[i + 1], strokes[i]
                i += 2
            else:
                i += 1
        if len(strokes) >= 4 and rng.random() < profile.swap_prob * 0.55:
            a, b = rng.sample(range(len(strokes)), 2)
            strokes[a], strokes[b] = strokes[b], strokes[a]
        if len(strokes) >= 6 and rng.random() < profile.swap_prob * 0.35:
            # Swap two halves (e.g., writing right radical before left radical)
            split = rng.randint(2, len(strokes) - 2)
            strokes = strokes[split:] + strokes[:split]

    # Reverse drawing direction on individual strokes occasionally
    if allow_order_aug and profile.reverse_prob > 0.0:
        for i in range(len(strokes)):
            if rng.random() < profile.reverse_prob:
                strokes[i] = strokes[i][::-1].copy()

    # 2. Per-stroke jitter, overshoot, and local stretch
    processed: list[np.ndarray] = []
    for st in strokes:
        s = st.copy()
        if profile.overshoot != 0.0:
            s = _apply_overshoot(s, profile.overshoot * rng.uniform(0.3, 1.3))
        dx = float(np_rng.normal(0.0, profile.stroke_jitter))
        dy = float(np_rng.normal(0.0, profile.stroke_jitter))
        sc = float(np_rng.uniform(0.94, 1.06))
        c = s.mean(axis=0, keepdims=True)
        s = (s - c) * sc + c + np.array([[dx, dy]], dtype=np.float32)
        processed.append(s)

    # 3. Cursive ligature fusion (連綿) when pen-up jump is short
    if profile.cursiveness > 0.0 and len(processed) >= 2:
        fused: list[np.ndarray] = [processed[0]]
        for nxt in processed[1:]:
            gap = float(np.linalg.norm(fused[-1][-1] - nxt[0]))
            if gap < 0.24 and rng.random() < profile.cursiveness:
                fused[-1] = _connect_strokes_ligature(fused[-1], nxt, steps=4)
            else:
                fused.append(nxt)
        processed = fused

    # 4. Motor-kinematics corner smoothing (Gaussian filter simulating rapid finger inertia)
    if profile.smooth_sigma > 0.15:
        for i, s in enumerate(processed):
            if len(s) >= 5:
                sm = s.copy()
                # Preserve start/end anchor slightly while rounding interior corners
                sm[:, 0] = gaussian_filter1d(s[:, 0], sigma=profile.smooth_sigma, mode="nearest")
                sm[:, 1] = gaussian_filter1d(s[:, 1], sigma=profile.smooth_sigma, mode="nearest")
                processed[i] = sm

    # 5. Low-frequency smooth 2D elastic warp + writer global affine (slant, aspect, tilt)
    px_freq = rng.uniform(1.0, 2.2) * math.pi
    py_freq = rng.uniform(1.0, 2.2) * math.pi
    px_phase = rng.uniform(0.0, 2.0 * math.pi)
    py_phase = rng.uniform(0.0, 2.0 * math.pi)
    amp = profile.elastic_amp

    # Small per-character variation on top of consistent writer slant/rotation
    slant = profile.slant + rng.uniform(-0.04, 0.04)
    rot = profile.rot_rad + math.radians(rng.uniform(-3.0, 3.0))
    ca, sa = math.cos(rot), math.sin(rot)
    ax = profile.aspect_x * rng.uniform(0.93, 1.07)

    out: list[np.ndarray] = []
    for s in processed:
        x = s[:, 0] - 0.5
        y = s[:, 1] - 0.5
        if amp > 1e-4:
            x = x + amp * np.sin(py_freq * (y + 0.5) + py_phase)
            y = y + amp * np.sin(px_freq * (x + 0.5) + px_phase)
        # Aspect & slant
        x2 = x * ax + y * slant
        y2 = y
        # Rotation
        xr = x2 * ca - y2 * sa + 0.5
        yr = x2 * sa + y2 * ca + 0.5
        st_out = np.stack([xr, yr], axis=1).astype(np.float32)
        out.append(resample_polyline(st_out, step=0.05, min_points=3))

    return out
