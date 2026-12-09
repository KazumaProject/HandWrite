"""V4 ARAN + 7-Channel Crossing-Safe Orientation Dataset (with True GlyphWiki Radical Augmentation).

Combines:
  - Stream A (50%): Direct 2D rendering from ~39 SIL OFL 1.1 Japanese fonts -> crisp thinning +
    elastic warp + ARAN single-char normalization -> 3x3 Structure Tensor 7ch orientation map
    ([ink, 0°, 45°, 90°, 135°, 0, 0]).
  - Stream B (50%): Freehand online strokes (`base_strokes_v1.json` + `human_variants.py`) with
    true GlyphWiki radical-level perturbation (`vocab/radical_groups_ja_v1.json`), parabolic bowing,
    variable pen radius [0.68..1.55], ARAN normalization, 7ch crossing-safe rasterization,
    and 60% signed-direction dropout on Ch 5..6.
  - Optional Clean MIT/CC0 Real-Data Stream (`real_train_dir`): seamlessly ingests permissive
    image folders (`<dir>/<char>/*.png`) or stroke JSONL files via the exact same 7ch map.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data_pipeline.corpus_builder import BUILTIN_IME_PHRASES, CONFUSABLE_GROUPS
from data_pipeline.dataset_v3 import (
    DIRECTION_SENSITIVE_CHARS,
    HARD_CONFUSABLE_CHARS,
    HELDOUT_FONT_IDS,
    FontStripRenderer,
    _elastic_warp_chw,
    _sharpen_ink,
    build_proto_allowed_chars,
)
from data_pipeline.human_variants import build_human_variants
from training.rasterizer import RASTER_HEIGHT, RASTER_MAX_WIDTH, RASTER_MIN_WIDTH, RASTER_PAD_X
from training.rasterizer_v4 import V4_CHANNELS, ink_to_orientation_7ch, rasterize_strokes_v4
from vocab import Vocab


def _apply_aran_to_single_ink(ink: np.ndarray, pad_x: int = int(RASTER_PAD_X)) -> np.ndarray:
    """Apply exact ARAN (r_new = sqrt(r_orig)) to a single-character grayscale ink patch [48, W]."""
    ys, xs = np.where(ink > 0.12)
    if len(ys) == 0:
        return ink
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = ink[y0:y1, x0:x1]
    ch_h, ch_w = crop.shape
    r_orig = max(ch_w, 1) / max(ch_h, 1)
    active_h = 40.0

    if r_orig > 2.2:
        r_new = min(4.0, math.sqrt(r_orig))
        new_w = int(round(active_h))
        new_h = max(4, int(round(active_h / r_new)))
        canvas_w = RASTER_MIN_WIDTH
    elif r_orig >= 1.0:
        r_new = min(1.45, math.sqrt(r_orig))
        new_h = int(round(active_h))
        new_w = max(4, int(round(active_h * r_new)))
        raw_w = max(RASTER_MIN_WIDTH, new_w + 2 * pad_x)
        canvas_w = int(math.ceil(raw_w / 8.0) * 8)
        canvas_w = max(RASTER_MIN_WIDTH, min(72, canvas_w))
    else:
        r_new = max(0.35, math.sqrt(r_orig))
        new_h = int(round(active_h))
        new_w = max(4, int(round(active_h * r_new)))
        canvas_w = RASTER_MIN_WIDTH

    im = Image.fromarray((np.clip(crop, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    im = im.resize((new_w, new_h), resample=Image.BILINEAR)
    rs = _sharpen_ink(np.asarray(im, dtype=np.float32) / 255.0)
    out = np.zeros((RASTER_HEIGHT, canvas_w), dtype=np.float32)
    ox = (canvas_w - new_w) // 2
    oy = (RASTER_HEIGHT - new_h) // 2
    out[oy : oy + new_h, ox : ox + new_w] = rs
    return out


def perturb_freehand_char_v4(
    strokes: Sequence[np.ndarray],
    ch: str,
    rng: random.Random,
    radical_groups: list[list[int]] | None = None,
    severity: float = 1.0,
) -> list[np.ndarray]:
    """Apply authentic human stroke physics + true GlyphWiki radical-level perturbation."""
    work = [np.asarray(s, dtype=np.float32).copy() for s in strokes if len(s) >= 1]
    n_st = len(work)
    if n_st == 0:
        return []

    # 1. True Radical-Level Perturbation (e.g. independently shift/scale 偏 vs 旁 or 冠 vs 脚!)
    if radical_groups and len(radical_groups) >= 2 and all(max(g) < n_st for g in radical_groups):
        multi_groups = [g for g in radical_groups if len(g) >= 2]
        if multi_groups and rng.random() < 0.80:
            for grp in radical_groups:
                g_pts = np.concatenate([work[i] for i in grp], axis=0)
                gcx, gcy = float(g_pts[:, 0].mean()), float(g_pts[:, 1].mean())
                gsx = rng.uniform(1.0 - 0.16 * severity, 1.0 + 0.16 * severity)
                gsy = rng.uniform(1.0 - 0.16 * severity, 1.0 + 0.16 * severity)
                gtx = rng.uniform(-0.08 * severity, 0.08 * severity)
                gty = rng.uniform(-0.08 * severity, 0.08 * severity)
                gang = math.radians(rng.uniform(-7.0 * severity, 7.0 * severity))
                ca, sa = math.cos(gang), math.sin(gang)
                for idx in grp:
                    s = work[idx]
                    dx = (s[:, 0] - gcx) * gsx
                    dy = (s[:, 1] - gcy) * gsy
                    s[:, 0] = gcx + dx * ca - dy * sa + gtx
                    s[:, 1] = gcy + dx * sa + dy * ca + gty
        elif n_st >= 4 and rng.random() < 0.70:
            # Primitive-only multi-stroke kanji (e.g., 飛, 東): spatial 2-part spread/shift
            axis = 0 if rng.random() < 0.65 else 1
            centroids = [float(s[:, axis].mean()) for s in work]
            med = float(np.median(centroids))
            spread = rng.uniform(-0.06, 0.12) * severity
            s_a = rng.uniform(0.88, 1.14)
            s_b = rng.uniform(0.88, 1.14)
            sh_a = rng.uniform(-0.06, 0.06) * severity
            sh_b = rng.uniform(-0.06, 0.06) * severity
            for s in work:
                if float(s[:, axis].mean()) <= med:
                    s[:, axis] = (s[:, axis] - med) * s_a + med - spread
                    s[:, 1 - axis] += sh_a
                else:
                    s[:, axis] = (s[:, axis] - med) * s_b + med + spread
                    s[:, 1 - axis] += sh_b
    elif n_st >= 4 and rng.random() < 0.65:
        axis = 0 if rng.random() < 0.65 else 1
        med = float(np.median([float(s[:, axis].mean()) for s in work]))
        spread = rng.uniform(-0.06, 0.11) * severity
        for s in work:
            s[:, axis] += -spread if float(s[:, axis].mean()) <= med else spread

    # 2. Global character affine (wide aspect up to 1.65x is cleanly normalized by ARAN!)
    sx = rng.uniform(0.75, 1.65)
    sy = rng.uniform(0.84, 1.16)
    theta = math.radians(rng.uniform(-10.0 * severity, 10.0 * severity))
    shear = rng.uniform(-0.22 * severity, 0.22 * severity)
    ct, st_sin = math.cos(theta), math.sin(theta)

    if len(work) >= 2 and rng.random() < 0.30:
        i, j = rng.randrange(len(work)), rng.randrange(len(work))
        work[i], work[j] = work[j], work[i]

    out: list[np.ndarray] = []
    for s in work:
        if ch not in DIRECTION_SENSITIVE_CHARS and len(s) >= 2 and rng.random() < 0.18:
            s = s[::-1].copy()

        cx, cy = float(s[:, 0].mean()), float(s[:, 1].mean())
        st_scale = rng.uniform(1.0 - 0.13 * severity, 1.0 + 0.13 * severity)
        st_ang = math.radians(rng.uniform(-8.0 * severity, 8.0 * severity))
        ca, sa = math.cos(st_ang), math.sin(st_ang)
        tx = rng.uniform(-0.05 * severity, 0.05 * severity)
        ty = rng.uniform(-0.05 * severity, 0.05 * severity)

        dx = (s[:, 0] - cx) * st_scale
        dy = (s[:, 1] - cy) * st_scale
        p = np.stack([cx + dx * ca - dy * sa + tx, cy + dx * sa + dy * ca + ty], axis=1).astype(np.float32)

        n = len(p)
        if n >= 3:
            chord = p[-1] - p[0]
            clen = float(np.hypot(chord[0], chord[1]))
            if clen > 0.08:
                perp = np.array([-chord[1] / clen, chord[0] / clen], dtype=np.float32)
                t = np.linspace(0.0, 1.0, n, dtype=np.float32)
                bow = rng.uniform(-0.075 * severity, 0.075 * severity) * clen
                p += (4.0 * t * (1.0 - t) * bow)[:, None] * perp[None, :]

                tang = chord / clen
                p[0] -= tang * rng.uniform(-0.03 * severity, 0.04 * severity)
                p[-1] += tang * rng.uniform(-0.03 * severity, 0.04 * severity)

            t = np.linspace(0.0, 1.0, n, dtype=np.float32)
            amp = rng.uniform(0.0, 0.015 * severity)
            ph1, ph2 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
            p[:, 0] += amp * np.sin(2.0 * math.pi * t + ph1)
            p[:, 1] += amp * np.cos(2.0 * math.pi * t + ph2)

        gx = (p[:, 0] - 0.5) * sx
        gy = (p[:, 1] - 0.5) * sy
        gx = gx + shear * gy
        rx = 0.5 + gx * ct - gy * st_sin
        ry = 0.5 + gx * st_sin + gy * ct
        out.append(np.stack([rx, ry], axis=1).astype(np.float32))

    # Optional fast-writing inter-stroke ligature (12%)
    if len(out) >= 2 and rng.random() < 0.12 * severity:
        idx = rng.randrange(len(out) - 1)
        p_end, p_start = out[idx][-1], out[idx + 1][0]
        if float(np.hypot(*(p_start - p_end))) < 0.42:
            mid = 0.5 * (p_end + p_start) + np.array(
                [rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04)], dtype=np.float32
            )
            bridge = np.stack([p_end, mid, p_start], axis=0)
            merged = np.concatenate([out[idx], bridge[1:-1], out[idx + 1]], axis=0)
            out = out[:idx] + [merged] + out[idx + 2 :]

    return out


class SumireV4Dataset(Dataset):
    """V4 ARAN + 7-Channel Crossing-Safe Dual-Head Dataset."""

    def __init__(
        self,
        vocab: Vocab,
        base_strokes_path: Path = Path("data/processed/base_strokes_v1.json"),
        radical_groups_path: Path = Path("vocab/radical_groups_ja_v1.json"),
        fonts_dir: Path = Path("data/fonts"),
        extra_corpus_path: Path | None = None,
        real_train_dir: Path | None = None,
        subset: str = "full",
        signed_dir_dropout: float = 0.60,
        samples_per_epoch: int = 120_000,
        heldout_eval: bool = False,
        seed: int = 42,
    ) -> None:
        self.vocab = vocab
        self.subset = subset
        self.signed_dir_dropout = signed_dir_dropout
        self.samples_per_epoch = samples_per_epoch
        self.heldout_eval = heldout_eval
        self.base_seed = seed

        raw = json.loads(base_strokes_path.read_text(encoding="utf-8"))
        self.base_strokes: dict[str, list[np.ndarray]] = {}
        for ch, entry in raw["chars"].items():
            sts = entry["strokes"] if isinstance(entry, dict) else entry
            self.base_strokes[ch] = [np.asarray(st, dtype=np.float32) for st in sts]

        self.radical_groups: dict[str, list[list[int]]] = (
            json.loads(radical_groups_path.read_text(encoding="utf-8"))
            if radical_groups_path.is_file()
            else {}
        )
        self.human_variants = build_human_variants()
        self.font_renderer = FontStripRenderer(fonts_dir=fonts_dir, heldout_only=heldout_eval)

        if subset == "proto":
            self.allowed_chars = build_proto_allowed_chars(vocab, target_kanji=500)
        else:
            self.allowed_chars = set(vocab.all_chars())

        self.allowed_list = sorted(self.allowed_chars & set(self.base_strokes.keys()))
        self.hard_chars = [ch for ch in HARD_CONFUSABLE_CHARS if ch in self.allowed_chars]
        self.hiragana = [vocab.tokens[i] for i in vocab.categories.get("hiragana", []) if vocab.tokens[i] in self.allowed_chars]
        self.katakana = [vocab.tokens[i] for i in vocab.categories.get("katakana", []) if vocab.tokens[i] in self.allowed_chars]
        self.kanji = [
            vocab.tokens[i]
            for cat in ("kanji_jis1", "kanji_joyo_extra", "kanji_common_extra")
            for i in vocab.categories.get(cat, [])
            if vocab.tokens[i] in self.allowed_chars
        ]
        self.ascii_alnum = [
            vocab.tokens[i]
            for cat in ("digits", "latin_upper", "latin_lower")
            for i in vocab.categories.get(cat, [])
            if vocab.tokens[i] in self.allowed_chars
        ]
        self.symbols = [
            vocab.tokens[i]
            for cat in ("jp_symbols", "ascii_symbols")
            for i in vocab.categories.get(cat, [])
            if vocab.tokens[i] in self.allowed_chars
        ]

        self.phrases: list[str] = [
            p for p in BUILTIN_IME_PHRASES if 1 <= len(p) <= 8 and all(c in self.allowed_chars for c in p)
        ]
        if extra_corpus_path is not None and extra_corpus_path.is_file():
            for line in extra_corpus_path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if 1 <= len(s) <= 8 and all(c in self.allowed_chars for c in s):
                    self.phrases.append(s)

        self.confusable_phrases = [
            p for p in (
                "めがね", "ぬるい", "すし", "おすし", "おすすめ", "めだか", "ぬの",
                "きつね", "さくら", "さかな", "きれい", "わかる", "ねる", "れい",
                "はる", "ほし", "まめ", "くるま", "ころも", "シャツ", "ツナ", "ソフト",
                "パン", "シン", "ツイン", "メロン", "ヌードル", "テスト", "システム",
                "東京駅", "日本国", "今日", "明日", "時間", "確認", "会議", "漢字", "飛行機",
            )
            if all(c in self.allowed_chars for c in p)
        ]

        # Optional clean MIT/CC0 real handwriting training samples (strictly separate from real_eval!)
        self.real_samples: list[tuple[str, str, object]] = []  # (kind: "img"|"strokes", label, payload)
        if not heldout_eval and real_train_dir is not None and real_train_dir.is_dir():
            self._load_real_train_dir(real_train_dir)

    def _load_real_train_dir(self, root: Path) -> None:
        # Format 1: JSONL files with {"label": ..., "strokes": [...]}
        for jf in sorted(root.glob("*.jsonl")):
            for ln in jf.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                lbl = str(rec.get("label", "")).strip()
                if lbl and all(c in self.allowed_chars for c in lbl) and rec.get("strokes"):
                    sts = [np.asarray(s, dtype=np.float32)[:, :2] for s in rec["strokes"] if len(s) >= 1]
                    if sts:
                        self.real_samples.append(("strokes", lbl, sts))
        # Format 2: Image folders `<root>/<char>/*.png|jpg` (e.g. MIT Kaggle Hiragana)
        for sub in sorted(root.iterdir()):
            if not sub.is_dir():
                continue
            lbl = sub.name
            if len(lbl) == 1 and lbl in self.allowed_chars:
                for img_p in sorted(sub.glob("*")):
                    if img_p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
                        self.real_samples.append(("img", lbl, img_p))

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _sample_single_char(self, rng: random.Random) -> str:
        r = rng.random()
        if r < 0.16 and self.hard_chars:
            return rng.choice(self.hard_chars)
        if r < 0.68 and self.kanji:
            return rng.choice(self.kanji)
        if r < 0.83 and self.hiragana:
            return rng.choice(self.hiragana)
        if r < 0.92 and self.katakana:
            return rng.choice(self.katakana)
        if r < 0.97 and self.ascii_alnum:
            return rng.choice(self.ascii_alnum)
        return rng.choice(self.symbols) if self.symbols else rng.choice(self.allowed_list)

    def _sample_text(self, rng: random.Random) -> str:
        r = rng.random()
        # 50% single characters (strong 2D Single-Char Head + Kanji coverage!)
        if r < 0.50:
            return self._sample_single_char(rng)
        if r < 0.70 and self.phrases:
            return rng.choice(self.phrases)
        if r < 0.78 and self.confusable_phrases:
            return rng.choice(self.confusable_phrases)
        if r < 0.85 and self.hard_chars:
            return "".join(rng.choice(self.hard_chars) for _ in range(rng.randint(2, 4)))
        n = rng.randint(2, 7)
        mode = rng.random()
        if mode < 0.40 and self.hiragana and self.kanji:
            return "".join(rng.choice(self.kanji if rng.random() < 0.45 else self.hiragana) for _ in range(n))
        if mode < 0.65 and self.kanji:
            return "".join(rng.choice(self.kanji) for _ in range(rng.randint(2, 4)))
        if mode < 0.82 and self.katakana:
            return "".join(rng.choice(self.katakana) for _ in range(rng.randint(2, 5)))
        return "".join(self._sample_single_char(rng) for _ in range(n))

    def _render_font_v4(self, text: str, rng: random.Random) -> np.ndarray | None:
        strip3 = self.font_renderer.render_strip(text, rng, augment=True)
        if strip3 is None:
            return None
        ink = strip3[0]
        if len(text) == 1:
            ink = _apply_aran_to_single_ink(ink)
        return ink_to_orientation_7ch(ink)

    def _render_freehand_v4(self, text: str, rng: random.Random) -> np.ndarray:
        all_strokes: list[np.ndarray] = []
        cursor_x = 0.0
        severity = rng.uniform(0.55, 1.25)

        for ch in text:
            hv = self.human_variants.get(ch)
            if hv and rng.random() < 0.62:
                base = rng.choice(hv)
                rad_grps = None
            else:
                base = self.base_strokes[ch]
                rad_grps = self.radical_groups.get(ch)

            char_strokes = perturb_freehand_char_v4(base, ch, rng, radical_groups=rad_grps, severity=severity)
            h_scale = rng.uniform(0.80, 1.20) if len(text) > 1 else 1.0
            y_shift = rng.uniform(-0.12, 0.12) if len(text) > 1 else 0.0

            xs = np.concatenate([s[:, 0] for s in char_strokes])
            c_xmin, c_xmax = float(xs.min()), float(xs.max())
            c_width = max(0.32, c_xmax - c_xmin)

            for s in char_strokes:
                p = s.copy()
                p[:, 0] = (p[:, 0] - c_xmin) * h_scale + cursor_x
                p[:, 1] = (p[:, 1] - 0.5) * h_scale + 0.5 + y_shift
                all_strokes.append(p)

            cursor_x += c_width * h_scale + rng.uniform(-0.05, 0.50) * h_scale

        if len(text) >= 2 and rng.random() < 0.55:
            slope = rng.uniform(-0.22, 0.22)
            for s in all_strokes:
                s[:, 1] += slope * s[:, 0]

        radius = rng.uniform(0.70, 1.55)
        include_signed = rng.random() >= self.signed_dir_dropout
        feat, _ = rasterize_strokes_v4(
            all_strokes,
            radius=radius,
            include_signed_dir=include_signed,
            detrend=True,
            upsample_sparse=False,
            force_single_aran=(len(text) == 1),
        )
        if rng.random() < 0.30:
            feat = _elastic_warp_chw(feat, rng, strength=rng.uniform(0.5, 1.3))
        return feat

    def _render_real_sample(self, rng: random.Random) -> tuple[np.ndarray, str] | None:
        kind, lbl, payload = rng.choice(self.real_samples)
        if kind == "strokes":
            sts = perturb_freehand_char_v4(payload, lbl, rng, severity=0.4) if len(lbl) == 1 else payload
            feat, _ = rasterize_strokes_v4(
                sts,
                radius=rng.uniform(0.85, 1.5),
                include_signed_dir=(rng.random() >= self.signed_dir_dropout),
                force_single_aran=(len(lbl) == 1),
            )
            return feat, lbl
        # Image file: auto-invert if black-on-white
        im = Image.open(payload).convert("L")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        if float(arr.mean()) > 0.5:
            arr = 1.0 - arr
        arr = _apply_aran_to_single_ink(_sharpen_ink(arr))
        feat = ink_to_orientation_7ch(arr)
        if rng.random() < 0.60:
            feat = _elastic_warp_chw(feat, rng, strength=rng.uniform(0.5, 1.2))
        return feat, lbl

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str, int]:
        rng = random.Random(self.base_seed + index * 10007) if self.heldout_eval else random.Random()

        # Optional 15% clean MIT/CC0 real handwriting blend when supplied
        if self.real_samples and rng.random() < 0.15:
            real_out = self._render_real_sample(rng)
            if real_out is not None:
                feat, text = real_out
                return (
                    torch.from_numpy(feat.copy()),
                    torch.tensor(self.vocab.encode(text), dtype=torch.long),
                    text,
                    1 if len(text) == 1 else 0,
                )

        text = self._sample_text(rng)
        use_font = (len(self.font_renderer.font_ids) > 0) and (rng.random() < 0.50)

        feat: np.ndarray | None = None
        if use_font:
            feat = self._render_font_v4(text, rng)
        if feat is None:
            feat = self._render_freehand_v4(text, rng)

        return (
            torch.from_numpy(feat.copy()),
            torch.tensor(self.vocab.encode(text), dtype=torch.long),
            text,
            1 if len(text) == 1 else 0,
        )


def collate_v4_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor, str, int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str], torch.Tensor]:
    c, h = batch[0][0].shape[0], batch[0][0].shape[1]
    max_w = max(item[0].shape[2] for item in batch)
    max_w = int(math.ceil(max_w / 8.0) * 8)

    bsz = len(batch)
    images = torch.zeros((bsz, c, h, max_w), dtype=torch.float32)
    input_widths = torch.zeros(bsz, dtype=torch.long)
    targets_list: list[torch.Tensor] = []
    target_lengths = torch.zeros(bsz, dtype=torch.long)
    texts: list[str] = []
    is_single = torch.zeros(bsz, dtype=torch.bool)

    for i, (img, tgt, txt, s_flag) in enumerate(batch):
        w = img.shape[2]
        images[i, :, :, :w] = img
        input_widths[i] = w
        targets_list.append(tgt)
        target_lengths[i] = len(tgt)
        texts.append(txt)
        is_single[i] = bool(s_flag)

    return images, input_widths, torch.cat(targets_list, dim=0), target_lengths, texts, is_single
