"""V3 2D Visual-Directional Dataset & Strip Composer (Clean Apache-2.0 Pipeline).

Combines two complementary, license-clean data streams 50/50:
  - Stream A (50%): Direct 2D rendering from ~39 SIL OFL 1.1 Japanese fonts
    with stroke-width normalization (morphological thinning/thickening) and 2D elastic warp.
    Feeds [ink, 0, 0] (no StrokeAligner bottleneck).
  - Stream B (50%): Freehand online stroke synthesis from base_strokes_v1.json +
    human_variants.py (3-stroke き, 2-stroke さ, open/closed め/ぬ/す/お, 2-stroke 口, etc.)
    with realistic per-stroke bowing/tilt/ligatures, variable pen radius, and 55% direction
    channel dropout (preserving canonical direction on シ/ツ/ソ/ン).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import Dataset

from data_pipeline.corpus_builder import BUILTIN_IME_PHRASES, CONFUSABLE_GROUPS, TextCurriculumSampler
from data_pipeline.human_variants import build_human_variants
from training.rasterizer import (
    RASTER_HEIGHT,
    RASTER_MAX_WIDTH,
    RASTER_MIN_WIDTH,
    RASTER_PAD_X,
    RASTER_PAD_Y,
    rasterize_strokes,
)
from vocab import Vocab, load_vocab

# Dedicated held-out handwriting fonts (NEVER used in training!)
HELDOUT_FONT_IDS: frozenset[str] = frozenset({
    "zen_kurenaido",
    "yusei_magic",
    "new_tegomin",
    "wdxl_lubrifont_jp_n",
})

# Direction-sensitive katakana whose stroke direction is NEVER randomly flipped
DIRECTION_SENSITIVE_CHARS: frozenset[str] = frozenset({"シ", "ツ", "ソ", "ン"})

# High-priority confusable characters oversampled in V3
HARD_CONFUSABLE_CHARS: tuple[str, ...] = tuple(
    dict.fromkeys(
        "めぬすおむわれねさきちはほまるろつっあいうえお"
        "シツソンノメヌクケタワウフコヨユロ口カ力ー一ニ二ハ八"
        "大小太犬人入土士未末日白目自待持特時議儀義犠微徴"
    )
)

# Everyday high-frequency kanji seed for Phase 2 fast prototype gate (~500 kanji)
_PROTO_KANJI_SEED = (
    "一二三四五六七八九十百千万億上下左右中大小長高安新古前後内外東西南北"
    "口目耳手足力気円玉王男女子学先生年日時分秒今朝昼夜週月火水木金土明昨"
    "京都市県区町村駅電車道橋家室門店社会社員仕事会議資料確認連絡報告予定"
    "空間世界日本国語文字漢字書入力変換東京渋谷新宿品川横浜大阪京都名古屋"
    "福岡札幌沖縄山川田森海空天雨雪風花草木竹石光音色白黒赤青黄緑茶春秋冬"
    "休読書見聞話言思知考行来帰出入立座歩走止待持特時作使送届買売飲食茶酒"
    "肉魚米麦卵牛乳野菜果物空港病院学校銀行郵便局警察公園図書館映画音楽写"
    "真電話携帯画面設定検索選択決定完了開始終了成功失敗問題解決理由方法結"
    "果状態変化増減継続移動登録削除更新保存共有通知返信質問回答説明紹介提"
    "案評価調査研究開発設計構築実装検証実験改善最適軽量高速正確便利安全安"
    "心快適自由自然環境生活健康運動睡眠旅行観光地図案内予約注文会計支払領"
    "収金額価格無料割引品質性能機能構造機構原理法則基準標準規格条件制限対"
    "象範囲領域分野種類分類項目要素成分構成配置配列順序段階過程手順工程計"
    "画戦略方針目標目的効果成果価値意味内容情報知識技術経験能力資格免許証"
    "明記録履歴統計分析予測判断承認許可禁止注意警告危険緊急重要必要十分可"
    "能直接間接具体抽象基本応用一般特別共通固有独自専門典型代表主要中心全"
    "体部分詳細概要要約結論佐藤鈴木高橋田中渡辺伊藤山本中村小林加藤吉田山"
    "田太犬入士未末白自清晴精請議儀義犠微徴徹撤鬱綺麗挨拶曖昧鍵誰椅子味"
    "噌餅鍋枕靴紐嘘噂虹謎肘膝頬蜂蜜醤油駅漢回図囲園鉄飛船港島橋寺神社城"
    "庭窓壁床屋根机箱袋紙筆墨絵歌踊遊笑泣怒喜驚愛恋友達家族父母兄弟姉妹"
    "夫婦子供赤坊老人医者教師店員客社長部長課長係長担当者責任者管理者"
)


def build_proto_allowed_chars(vocab: Vocab, target_kanji: int = 500) -> set[str]:
    """Build the ~780-char Phase 2 prototype character set (all kana/ASCII/symbols + top-500 kanji)."""
    allowed: set[str] = set()
    for cat in ("hiragana", "katakana", "digits", "latin_upper", "latin_lower", "jp_symbols", "ascii_symbols"):
        for idx in vocab.categories.get(cat, []):
            allowed.add(vocab.tokens[idx])

    kanji_list: list[str] = []
    seen: set[str] = set()
    for ch in _PROTO_KANJI_SEED:
        if ch in vocab.char_to_id and ch not in seen and ch not in allowed:
            kanji_list.append(ch)
            seen.add(ch)
    # Fill up to target_kanji from JIS1 kanji in vocab order
    for idx in vocab.categories.get("kanji_jis1", []):
        if len(kanji_list) >= target_kanji:
            break
        ch = vocab.tokens[idx]
        if ch not in seen:
            kanji_list.append(ch)
            seen.add(ch)

    allowed.update(kanji_list[:target_kanji])
    return allowed


def _morph_min_3x3(img: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy 3x3 morphological erosion."""
    p = np.pad(img, 1, mode="constant", constant_values=0.0)
    out = p[1:-1, 1:-1]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            y0, y1 = 1 + dy, p.shape[0] - 1 + dy
            x0, x1 = 1 + dx, p.shape[1] - 1 + dx
            out = np.minimum(out, p[y0:y1, x0:x1])
    return out


def _morph_max_3x3(img: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy 3x3 morphological dilation."""
    p = np.pad(img, 1, mode="constant", constant_values=0.0)
    out = p[1:-1, 1:-1]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            y0, y1 = 1 + dy, p.shape[0] - 1 + dy
            x0, x1 = 1 + dx, p.shape[1] - 1 + dx
            out = np.maximum(out, p[y0:y1, x0:x1])
    return out


def _sharpen_ink(img: np.ndarray) -> np.ndarray:
    """Restore crisp anti-aliased stroke edges after bilinear warp/resize (eliminates font blur)."""
    pos = img[img > 0.10]
    if len(pos) > 0:
        peak = float(np.percentile(pos, 92))
        if peak > 0.15:
            img = img / max(peak, 0.30)
    # Soft crisp threshold: eliminates blurry 0.05..0.16 halo while keeping 1px anti-aliasing
    return np.clip((img - 0.12) / 0.76, 0.0, 1.0)


def _normalize_font_stroke_width(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Normalize bold/thin font glyph bitmaps into crisp human pen-stroke thickness."""
    nz = img > 0.12
    if not np.any(nz):
        return img
    ys, xs = np.where(nz)
    crop = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    density = float(crop.mean())

    out = img
    if density > 0.25:
        eroded = _morph_min_3x3(out)
        k = rng.uniform(0.35, 0.75)
        out = out - k * (out - eroded)
        if density > 0.36:
            eroded2 = _morph_min_3x3(out)
            out = out - rng.uniform(0.20, 0.45) * (out - eroded2)
    elif density < 0.11:
        dilated = _morph_max_3x3(out)
        k = rng.uniform(0.15, 0.45)
        out = out + k * (dilated - out)
    else:
        r = rng.random()
        if r < 0.30:
            eroded = _morph_min_3x3(out)
            out = out - rng.uniform(0.15, 0.45) * (out - eroded)
        elif r < 0.50:
            dilated = _morph_max_3x3(out)
            out = out + rng.uniform(0.10, 0.30) * (dilated - out)

    return _sharpen_ink(out)


def _elastic_warp_chw(
    tensor: np.ndarray,
    rng: random.Random,
    strength: float = 2.0,
) -> np.ndarray:
    """Apply smooth 2D elastic displacement field to [C, H, W] tensor using bilinear sampling."""
    c, h, w = tensor.shape
    gh = 4
    gw = max(4, min(16, w // 16 + 2))
    # Coarse Gaussian displacement grid
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    dx_coarse = np_rng.normal(0.0, strength, size=(gh, gw)).astype(np.float32)
    dy_coarse = np_rng.normal(0.0, strength, size=(gh, gw)).astype(np.float32)
    # Zero borders slightly so ink stays inside canvas
    dx_coarse[:, 0] *= 0.3
    dx_coarse[:, -1] *= 0.3
    dy_coarse[0, :] *= 0.3
    dy_coarse[-1, :] *= 0.3

    dx_img = np.asarray(
        Image.fromarray(dx_coarse, mode="F").resize((w, h), resample=Image.BILINEAR),
        dtype=np.float32,
    )
    dy_img = np.asarray(
        Image.fromarray(dy_coarse, mode="F").resize((w, h), resample=Image.BILINEAR),
        dtype=np.float32,
    )

    xs = np.arange(w, dtype=np.float32)[None, :] + dx_img
    ys = np.arange(h, dtype=np.float32)[:, None] + dy_img

    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    fx = xs - x0
    fy = ys - y0

    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x0 + 1, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y0 + 1, 0, h - 1)

    valid = (xs >= 0.0) & (xs <= w - 1.0) & (ys >= 0.0) & (ys <= h - 1.0)
    w00 = (1.0 - fx) * (1.0 - fy)
    w01 = fx * (1.0 - fy)
    w10 = (1.0 - fx) * fy
    w11 = fx * fy

    out = np.zeros_like(tensor)
    for ch in range(c):
        src = tensor[ch]
        val = (
            w00 * src[y0c, x0c]
            + w01 * src[y0c, x1c]
            + w10 * src[y1c, x0c]
            + w11 * src[y1c, x1c]
        )
        out[ch] = np.where(valid, val, 0.0)
    return out


class FontStripRenderer:
    """Fast direct 2D renderer over SIL OFL 1.1 Japanese fonts with per-worker glyph caching."""

    def __init__(
        self,
        fonts_dir: Path = Path("data/fonts"),
        heldout_only: bool = False,
        font_size: int = 44,
    ) -> None:
        self.fonts_dir = fonts_dir
        self.font_size = font_size
        manifest_path = fonts_dir / "font_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            entries = manifest.get("fonts", [])
        else:
            entries = [
                {"id": p.stem, "file": str(p), "vocab_ratio": 0.99}
                for p in sorted(fonts_dir.glob("*.ttf"))
            ]

        self.font_paths: dict[str, Path] = {}
        for e in entries:
            fid = e["id"]
            if e.get("vocab_ratio", 1.0) < 0.90:
                continue
            is_heldout = fid in HELDOUT_FONT_IDS
            if heldout_only != is_heldout:
                continue
            p = Path(e["file"])
            if not p.is_file():
                p = fonts_dir / f"{fid}.ttf"
            if p.is_file():
                self.font_paths[fid] = p

        self.font_ids = sorted(self.font_paths.keys())
        self._pil_fonts: dict[str, ImageFont.FreeTypeFont] = {}
        self._glyph_cache: dict[tuple[str, str], np.ndarray | None] = {}
        self._max_cache = 24_000

    def _get_font(self, fid: str) -> ImageFont.FreeTypeFont:
        f = self._pil_fonts.get(fid)
        if f is None:
            f = ImageFont.truetype(str(self.font_paths[fid]), self.font_size)
            self._pil_fonts[fid] = f
        return f

    def render_char_box(self, fid: str, ch: str) -> np.ndarray | None:
        """Render a single char into a 48x48 float32 image preserving em-box vertical position."""
        key = (fid, ch)
        if key in self._glyph_cache:
            return self._glyph_cache[key]

        font = self._get_font(fid)
        canvas_sz = 64
        im = Image.new("L", (canvas_sz, canvas_sz), 0)
        draw = ImageDraw.Draw(im)
        try:
            bbox = draw.textbbox((0, 0), ch, font=font)
        except Exception:
            self._glyph_cache[key] = None
            return None
        if bbox is None or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            self._glyph_cache[key] = None
            return None

        gw = bbox[2] - bbox[0]
        gh = bbox[3] - bbox[1]
        # Center horizontally; preserve relative em-box vertical placement for small kana/punctuation
        x_off = (canvas_sz - gw) * 0.5 - bbox[0]
        # Font baseline sits around y = 12 + ascent; center standard glyphs around y=32
        ascent, descent = font.getmetrics()
        em_center = (ascent + descent) * 0.5
        y_off = (canvas_sz * 0.5) - em_center
        # Clamp if glyph overflows
        if bbox[1] + y_off < 2:
            y_off = 2 - bbox[1]
        elif bbox[3] + y_off > canvas_sz - 2:
            y_off = (canvas_sz - 2) - bbox[3]

        draw.text((x_off, y_off), ch, fill=255, font=font)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        if float(arr.max()) < 0.15:
            self._glyph_cache[key] = None
            return None

        # Crop to 48px vertical band centered at canvas_sz/2, keep horizontal active region + 2px pad
        arr = arr[8:56, :]  # [48, 64]
        col_max = arr.max(axis=0)
        nz_cols = np.where(col_max > 0.05)[0]
        if len(nz_cols) == 0:
            self._glyph_cache[key] = None
            return None
        c0 = max(0, int(nz_cols[0]) - 2)
        c1 = min(canvas_sz, int(nz_cols[-1]) + 3)
        patch = arr[:, c0:c1].copy()

        if len(self._glyph_cache) >= self._max_cache:
            self._glyph_cache.clear()
        self._glyph_cache[key] = patch
        return patch

    def render_strip(
        self,
        text: str,
        rng: random.Random,
        augment: bool = True,
    ) -> np.ndarray | None:
        """Render a 1..8 char string using a random SIL OFL font into [3, 48, W] (Ch1=Ch2=0)."""
        if not self.font_ids:
            return None
        fid = rng.choice(self.font_ids)
        patches: list[np.ndarray] = []
        for ch in text:
            p = self.render_char_box(fid, ch)
            if p is None:
                # Fallback to another available font
                for alt_fid in self.font_ids:
                    p = self.render_char_box(alt_fid, ch)
                    if p is not None:
                        break
            if p is None:
                return None
            patches.append(p)

        # Apply per-character human geometric jitter + stroke-width normalization
        # Wide aspect ratios (up to 1.75x) are common on laptop trackpads & wide phone boxes!
        is_single = len(patches) == 1
        warped_patches: list[np.ndarray] = []
        for p in patches:
            g = _normalize_font_stroke_width(p, rng) if augment else p.copy()
            if augment:
                # Per-char rotation, shear, scale (including wide human trackpad/mouse aspect!)
                angle = rng.uniform(-10.0, 10.0)
                shear = rng.uniform(-0.22, 0.22)
                sx = rng.uniform(0.78, 1.75) if is_single else rng.uniform(0.80, 1.40)
                sy = rng.uniform(0.82, 1.15)
                dy = rng.uniform(-3.0, 3.0)

                gh, gw = g.shape
                new_w = max(8, min(92, int(round(gw * sx + 10))))
                im = Image.fromarray((g * 255.0).astype(np.uint8), mode="L")
                # Center on padded canvas before affine
                pad_im = Image.new("L", (new_w, RASTER_HEIGHT), 0)
                ox = (new_w - gw) // 2
                pad_im.paste(im, (ox, 0))
                cx, cy = new_w * 0.5, RASTER_HEIGHT * 0.5
                rad = math.radians(-angle)
                ca, sa = math.cos(rad), math.sin(rad)
                # Inverse affine matrix (dst -> src)
                a = (ca / sx)
                b = (sa / sx) + shear
                c = cx - a * cx - b * cy
                d = (-sa / sy)
                e = (ca / sy)
                f = cy - d * cx - e * cy - dy
                pad_im = pad_im.transform(
                    (new_w, RASTER_HEIGHT),
                    Image.AFFINE,
                    (a, b, c, d, e, f),
                    resample=Image.BILINEAR,
                )
                g = np.asarray(pad_im, dtype=np.float32) / 255.0
                # Re-tighten horizontally
                nz = np.where(g.max(axis=0) > 0.05)[0]
                if len(nz) > 0:
                    g = g[:, max(0, int(nz[0]) - 1) : min(new_w, int(nz[-1]) + 2)]
            warped_patches.append(g)

        # Compose horizontal strip
        gaps = [
            int(round(rng.uniform(-2.0, 16.0))) if augment else 6
            for _ in range(max(0, len(warped_patches) - 1))
        ]
        total_ink_w = sum(p.shape[1] for p in warped_patches) + sum(gaps)
        pad_x = int(RASTER_PAD_X)
        raw_w = max(RASTER_MIN_WIDTH, total_ink_w + 2 * pad_x)
        if raw_w > RASTER_MAX_WIDTH:
            scale_x = (RASTER_MAX_WIDTH - 2 * pad_x) / max(total_ink_w, 1)
            canvas_w = RASTER_MAX_WIDTH
        else:
            scale_x = 1.0
            canvas_w = int(math.ceil(raw_w / 8.0) * 8)
            canvas_w = max(RASTER_MIN_WIDTH, min(RASTER_MAX_WIDTH, canvas_w))

        strip_ink = np.zeros((RASTER_HEIGHT, max(total_ink_w + 2 * pad_x, canvas_w)), dtype=np.float32)
        cursor = (strip_ink.shape[1] - total_ink_w) // 2 if scale_x == 1.0 else pad_x
        for i, p in enumerate(warped_patches):
            pw = p.shape[1]
            x0 = max(0, cursor)
            x1 = min(strip_ink.shape[1], cursor + pw)
            px0 = x0 - cursor
            px1 = px0 + (x1 - x0)
            if x1 > x0:
                strip_ink[:, x0:x1] = np.maximum(strip_ink[:, x0:x1], p[:, px0:px1])
            cursor += pw + (gaps[i] if i < len(gaps) else 0)

        # Match rasterizer's active vertical span (~40px inside 48px) across the whole strip
        ys_nz, xs_nz = np.where(strip_ink > 0.12)
        if len(ys_nz) > 0:
            y0, y1 = int(ys_nz.min()), int(ys_nz.max()) + 1
            x0, x1 = int(xs_nz.min()), int(xs_nz.max()) + 1
            crop = strip_ink[y0:y1, x0:x1]
            ch_h, ch_w = crop.shape
            # Only rescale vertically if not a flat single symbol like '一' or 'ー'
            if not (len(text) <= 2 and ch_h < 0.35 * ch_w):
                target_h = int(round(rng.uniform(36.0, 42.0))) if augment else 40
                scale_v = target_h / max(ch_h, 1)
                new_w = max(4, int(round(ch_w * scale_v)))
                if new_w + 2 * pad_x > RASTER_MAX_WIDTH:
                    scale_v *= (RASTER_MAX_WIDTH - 2 * pad_x) / max(new_w, 1)
                    target_h = max(12, int(round(ch_h * scale_v)))
                    new_w = max(4, int(round(ch_w * scale_v)))
                im_c = Image.fromarray((np.clip(crop, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
                im_c = im_c.resize((new_w, target_h), resample=Image.BILINEAR)
                crop_rs = np.asarray(im_c, dtype=np.float32) / 255.0
                # Re-normalize peak intensity after resize
                pos_c = crop_rs[crop_rs > 0.12]
                if len(pos_c) > 0:
                    crop_rs = np.clip(crop_rs / max(float(np.percentile(pos_c, 92)), 0.35), 0.0, 1.0)
                raw_w2 = max(RASTER_MIN_WIDTH, new_w + 2 * pad_x)
                canvas_w = int(math.ceil(raw_w2 / 8.0) * 8)
                canvas_w = max(RASTER_MIN_WIDTH, min(RASTER_MAX_WIDTH, canvas_w))
                strip_ink = np.zeros((RASTER_HEIGHT, canvas_w), dtype=np.float32)
                ox = (canvas_w - new_w) // 2
                oy = (RASTER_HEIGHT - target_h) // 2
                strip_ink[oy : oy + target_h, ox : ox + new_w] = crop_rs

        tensor = np.zeros((3, RASTER_HEIGHT, canvas_w), dtype=np.float32)
        tensor[0] = strip_ink

        if augment:
            # 2D smooth elastic deformation simulating freehand shape variation
            if rng.random() < 0.80:
                tensor = _elastic_warp_chw(tensor, rng, strength=rng.uniform(0.8, 2.0))
            # Crisp edge restoration so Stream A matches sharp human strokes (no triple-bilinear blur!)
            tensor[0] = _sharpen_ink(tensor[0])
            # Occasional subtle ink skip / touch gap
            if rng.random() < 0.18:
                n_holes = rng.randint(1, 2)
                for _ in range(n_holes):
                    hx = rng.randint(4, max(5, canvas_w - 5))
                    hy = rng.randint(4, RASTER_HEIGHT - 5)
                    hr = rng.randint(1, 2)
                    tensor[0, hy - hr : hy + hr + 1, hx - hr : hx + hr + 1] *= rng.uniform(0.15, 0.55)
            tensor[0] = np.clip(tensor[0] * rng.uniform(0.92, 1.06), 0.0, 1.0)

        return tensor


def perturb_freehand_char(
    strokes: Sequence[np.ndarray],
    ch: str,
    rng: random.Random,
    severity: float = 1.0,
    allow_wide_aspect: bool = True,
) -> list[np.ndarray]:
    """Apply realistic human freehand stroke physics to a [0, 1] x [0, 1] character."""
    out: list[np.ndarray] = []

    # Global character-level affine (including wide 1.3x-1.75x trackpad/mouse handwriting!)
    if allow_wide_aspect:
        sx = rng.uniform(0.75, 1.75)
    else:
        sx = rng.uniform(1.0 - 0.18 * severity, 1.0 + 0.35 * severity)
    sy = rng.uniform(1.0 - 0.16 * severity, 1.0 + 0.16 * severity)
    theta = math.radians(rng.uniform(-10.0 * severity, 10.0 * severity))
    shear = rng.uniform(-0.22 * severity, 0.22 * severity)
    ct, st_sin = math.cos(theta), math.sin(theta)

    # Optionally shuffle stroke order (only affects tiny overlap precedence)
    work = [np.asarray(s, dtype=np.float32).copy() for s in strokes if len(s) >= 1]

    # Radical / part-level spacing jitter on multi-stroke kanji (simulates spread-out human kanji like '飛')
    if len(work) >= 4 and rng.random() < 0.65:
        axis = 0 if rng.random() < 0.65 else 1
        centroids = [float(s[:, axis].mean()) for s in work]
        split_val = float(np.median(centroids))
        spread = rng.uniform(-0.06, 0.11) * severity
        shift_a = rng.uniform(-0.05, 0.05) * severity
        shift_b = rng.uniform(-0.05, 0.05) * severity
        scale_a = rng.uniform(0.90, 1.12)
        scale_b = rng.uniform(0.90, 1.12)
        for s in work:
            c_ax = float(s[:, axis].mean())
            if c_ax <= split_val:
                s[:, axis] = (s[:, axis] - split_val) * scale_a + split_val - spread
                s[:, 1 - axis] += shift_a
            else:
                s[:, axis] = (s[:, axis] - split_val) * scale_b + split_val + spread
                s[:, 1 - axis] += shift_b

    if len(work) >= 2 and rng.random() < 0.30:
        # Swap a random pair of strokes
        i = rng.randrange(len(work))
        j = rng.randrange(len(work))
        work[i], work[j] = work[j], work[i]

    for s in work:
        # Random per-stroke direction flip (NEVER on シ/ツ/ソ/ン!)
        if ch not in DIRECTION_SENSITIVE_CHARS and len(s) >= 2 and rng.random() < 0.15:
            s = s[::-1].copy()

        # Per-stroke local jitter (translation, scale, tilt)
        cx, cy = float(s[:, 0].mean()), float(s[:, 1].mean())
        st_scale = rng.uniform(1.0 - 0.13 * severity, 1.0 + 0.13 * severity)
        st_ang = math.radians(rng.uniform(-8.0 * severity, 8.0 * severity))
        ca, sa = math.cos(st_ang), math.sin(st_ang)
        tx = rng.uniform(-0.055 * severity, 0.055 * severity)
        ty = rng.uniform(-0.055 * severity, 0.055 * severity)

        dx = (s[:, 0] - cx) * st_scale
        dy = (s[:, 1] - cy) * st_scale
        nx = cx + dx * ca - dy * sa + tx
        ny = cy + dx * sa + dy * ca + ty
        p = np.stack([nx, ny], axis=1).astype(np.float32)

        # Parabolic bowing + smooth hand tremor on multi-point strokes
        n = len(p)
        if n >= 3:
            chord = p[-1] - p[0]
            clen = float(np.hypot(chord[0], chord[1]))
            if clen > 0.08:
                perp = np.array([-chord[1] / clen, chord[0] / clen], dtype=np.float32)
                t = np.linspace(0.0, 1.0, n, dtype=np.float32)
                bow = rng.uniform(-0.07 * severity, 0.07 * severity) * clen
                p += (4.0 * t * (1.0 - t) * bow)[:, None] * perp[None, :]

                # Slight endpoint overshoot / undershoot (open corners)
                tang = chord / clen
                p[0] -= tang * rng.uniform(-0.03 * severity, 0.04 * severity)
                p[-1] += tang * rng.uniform(-0.03 * severity, 0.04 * severity)

            # Low-frequency smooth hand wiggle
            t = np.linspace(0.0, 1.0, n, dtype=np.float32)
            amp = rng.uniform(0.0, 0.016 * severity)
            ph1, ph2 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
            p[:, 0] += amp * np.sin(2.0 * math.pi * t + ph1)
            p[:, 1] += amp * np.cos(2.0 * math.pi * t + ph2)

        # Global character affine around (0.5, 0.5)
        gx = (p[:, 0] - 0.5) * sx
        gy = (p[:, 1] - 0.5) * sy
        gx = gx + shear * gy
        rx = 0.5 + gx * ct - gy * st_sin
        ry = 0.5 + gx * st_sin + gy * ct
        out.append(np.stack([rx, ry], axis=1).astype(np.float32))

    # Optional fast-writing ligature connecting two close consecutive strokes (12%)
    if len(out) >= 2 and rng.random() < 0.12 * severity:
        idx = rng.randrange(len(out) - 1)
        p_end = out[idx][-1]
        p_start = out[idx + 1][0]
        if float(np.hypot(*(p_start - p_end))) < 0.42:
            mid = 0.5 * (p_end + p_start) + np.array(
                [rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04)], dtype=np.float32
            )
            bridge = np.stack([p_end, mid, p_start], axis=0)
            merged = np.concatenate([out[idx], bridge[1:-1], out[idx + 1]], axis=0)
            out = out[:idx] + [merged] + out[idx + 2 :]

    return out


class SumireV3Dataset(Dataset):
    """Unified V3 2D Visual-Directional Dataset (50% Multi-Font 2D + 50% Freehand Strokes)."""

    def __init__(
        self,
        vocab: Vocab,
        base_strokes_path: Path = Path("data/processed/base_strokes_v1.json"),
        fonts_dir: Path = Path("data/fonts"),
        extra_corpus_path: Path | None = None,
        subset: str = "full",  # "proto" (~780 chars) or "full" (3,355 chars)
        in_channels: int = 3,  # 1 or 3
        direction_dropout: float = 0.55,
        samples_per_epoch: int = 120_000,
        heldout_eval: bool = False,
        seed: int = 42,
    ) -> None:
        self.vocab = vocab
        self.subset = subset
        self.in_channels = in_channels
        self.direction_dropout = direction_dropout
        self.samples_per_epoch = samples_per_epoch
        self.heldout_eval = heldout_eval
        self.base_seed = seed

        raw = json.loads(base_strokes_path.read_text(encoding="utf-8"))
        self.base_strokes: dict[str, list[np.ndarray]] = {}
        for ch, entry in raw["chars"].items():
            sts = entry["strokes"] if isinstance(entry, dict) else entry
            self.base_strokes[ch] = [np.asarray(st, dtype=np.float32) for st in sts]
        self.human_variants = build_human_variants()
        self.font_renderer = FontStripRenderer(fonts_dir=fonts_dir, heldout_only=heldout_eval)

        if subset == "proto":
            self.allowed_chars = build_proto_allowed_chars(vocab, target_kanji=500)
        else:
            self.allowed_chars = set(vocab.all_chars())

        self.allowed_list = sorted(self.allowed_chars & set(self.base_strokes.keys()))
        self.hard_chars = [ch for ch in HARD_CONFUSABLE_CHARS if ch in self.allowed_chars]
        self.hiragana = [
            vocab.tokens[i] for i in vocab.categories.get("hiragana", []) if vocab.tokens[i] in self.allowed_chars
        ]
        self.katakana = [
            vocab.tokens[i] for i in vocab.categories.get("katakana", []) if vocab.tokens[i] in self.allowed_chars
        ]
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

        # Filter phrases to allowed subset
        self.phrases: list[str] = [
            p for p in BUILTIN_IME_PHRASES if 1 <= len(p) <= 8 and all(c in self.allowed_chars for c in p)
        ]
        if extra_corpus_path is not None and extra_corpus_path.is_file():
            for line in extra_corpus_path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if 1 <= len(s) <= 8 and all(c in self.allowed_chars for c in s):
                    self.phrases.append(s)

        self.confusable_groups: list[str] = [
            "".join(c for c in g if c in self.allowed_chars)
            for g in CONFUSABLE_GROUPS
        ]
        self.confusable_groups = [g for g in self.confusable_groups if len(g) >= 2]

        # Build realistic short phrase pool for confusable kana in context
        self.confusable_phrases = [
            p for p in (
                "めがね", "ぬるい", "すし", "おすし", "おすすめ", "めだか", "ぬの",
                "きつね", "さくら", "さかな", "きれい", "わかる", "ねる", "れい",
                "はる", "ほし", "まめ", "くるま", "ころも", "シャツ", "ツナ", "ソフト",
                "パン", "シン", "ツイン", "メロン", "ヌードル", "テスト", "システム",
                "めぬ", "すお", "われね", "さき", "シツ", "ソン", "大太犬", "人入",
                "東京駅", "日本国", "今日", "明日", "時間", "確認", "会議", "漢字",
            )
            if all(c in self.allowed_chars for c in p)
        ]

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _sample_single_char(self, rng: random.Random) -> str:
        r = rng.random()
        if r < 0.16 and self.hard_chars:
            # 2.5x-3x oversampling of critical confusable chars (め/ぬ, す/お, シ/ツ, etc.)
            return rng.choice(self.hard_chars)
        if r < 0.66 and self.kanji:
            return rng.choice(self.kanji)
        if r < 0.82 and self.hiragana:
            return rng.choice(self.hiragana)
        if r < 0.91 and self.katakana:
            return rng.choice(self.katakana)
        if r < 0.96 and self.ascii_alnum:
            return rng.choice(self.ascii_alnum)
        return rng.choice(self.symbols) if self.symbols else rng.choice(self.allowed_list)

    def _sample_text(self, rng: random.Random) -> str:
        r = rng.random()
        if r < 0.36:
            return self._sample_single_char(rng)
        if r < 0.56 and self.phrases:
            return rng.choice(self.phrases)
        if r < 0.66 and self.confusable_phrases:
            return rng.choice(self.confusable_phrases)
        if r < 0.78 and self.confusable_groups:
            # Random 2-4 char sequence drawn from hard/confusable chars
            n = rng.randint(2, 4)
            return "".join(rng.choice(self.hard_chars) for _ in range(n))
        # Arbitrary multi-char composition (2..8 chars) so recognizer generalizes beyond fixed words
        n = rng.randint(2, 8)
        mode = rng.random()
        if mode < 0.35 and self.hiragana and self.kanji:
            # Mixed kanji + hiragana
            return "".join(
                rng.choice(self.kanji if rng.random() < 0.45 else self.hiragana)
                for _ in range(n)
            )
        if mode < 0.55 and self.kanji:
            # Multi-kanji compounds (2..4)
            return "".join(rng.choice(self.kanji) for _ in range(rng.randint(2, 4)))
        if mode < 0.75 and self.katakana:
            return "".join(rng.choice(self.katakana) for _ in range(rng.randint(2, 6)))
        if mode < 0.88 and self.ascii_alnum:
            return "".join(rng.choice(self.ascii_alnum) for _ in range(rng.randint(2, 6)))
        return "".join(self._sample_single_char(rng) for _ in range(n))

    def _render_freehand_strip(self, text: str, rng: random.Random) -> np.ndarray:
        """Synthesize freehand online strokes for text and rasterize to [3, 48, W]."""
        all_strokes: list[np.ndarray] = []
        cursor_x = 0.0
        severity = rng.uniform(0.55, 1.25)

        for idx, ch in enumerate(text):
            # Pick human variant 60% of the time if available
            hv = self.human_variants.get(ch)
            if hv and rng.random() < 0.60:
                base = rng.choice(hv)
            else:
                base = self.base_strokes[ch]

            char_strokes = perturb_freehand_char(
                base, ch, rng, severity=severity, allow_wide_aspect=(len(text) == 1)
            )
            # Per-character height and baseline jitter
            h_scale = rng.uniform(0.80, 1.20) if len(text) > 1 else 1.0
            y_shift = rng.uniform(-0.12, 0.12) if len(text) > 1 else 0.0

            xs = np.concatenate([s[:, 0] for s in char_strokes])
            c_xmin, c_xmax = float(xs.min()), float(xs.max())
            c_width = max(0.32, c_xmax - c_xmin)

            placed: list[np.ndarray] = []
            for s in char_strokes:
                p = s.copy()
                p[:, 0] = (p[:, 0] - c_xmin) * h_scale + cursor_x
                p[:, 1] = (p[:, 1] - 0.5) * h_scale + 0.5 + y_shift
                placed.append(p)
            all_strokes.extend(placed)

            gap = rng.uniform(-0.05, 0.50) * h_scale
            cursor_x += c_width * h_scale + gap

        # Global strip slope on multi-char (rasterizer detrend will straighten most of it!)
        if len(text) >= 2 and rng.random() < 0.55:
            slope = rng.uniform(-0.22, 0.22)
            for s in all_strokes:
                s[:, 1] += slope * s[:, 0]

        radius = rng.uniform(0.68, 1.55)
        include_dir = (self.in_channels == 3) and (rng.random() >= self.direction_dropout)
        tensor = rasterize_strokes(
            all_strokes,
            radius=radius,
            include_direction=include_dir,
            detrend=True,
            upsample_sparse=False,  # synthetic curves already smooth
        )

        # Optional mild 2D elastic warp for extra freehand shape richness
        if rng.random() < 0.35:
            tensor = _elastic_warp_chw(tensor, rng, strength=rng.uniform(0.6, 1.5))

        return tensor

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        # Deterministic per-index + epoch-varied seed in eval, randomized in train
        if self.heldout_eval:
            rng = random.Random(self.base_seed + index * 10007)
        else:
            rng = random.Random()

        text = self._sample_text(rng)
        use_font = (len(self.font_renderer.font_ids) > 0) and (rng.random() < 0.50)

        tensor: np.ndarray | None = None
        if use_font:
            tensor = self.font_renderer.render_strip(text, rng, augment=True)
        if tensor is None:
            tensor = self._render_freehand_strip(text, rng)

        if self.in_channels == 1:
            tensor = tensor[:1]

        target_ids = self.vocab.encode(text)
        return (
            torch.from_numpy(tensor.copy()),
            torch.tensor(target_ids, dtype=torch.long),
            text,
        )


def collate_v3_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor, str]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """Pad variable-width [C, 48, W_i] tensors rightwards to max_W (multiple of 8)."""
    c = batch[0][0].shape[0]
    h = batch[0][0].shape[1]
    max_w = max(item[0].shape[2] for item in batch)
    max_w = int(math.ceil(max_w / 8.0) * 8)

    bsz = len(batch)
    images = torch.zeros((bsz, c, h, max_w), dtype=torch.float32)
    input_widths = torch.zeros(bsz, dtype=torch.long)
    targets_list: list[torch.Tensor] = []
    target_lengths = torch.zeros(bsz, dtype=torch.long)
    texts: list[str] = []

    for i, (img, tgt, txt) in enumerate(batch):
        w = img.shape[2]
        images[i, :, :, :w] = img
        input_widths[i] = w
        targets_list.append(tgt)
        target_lengths[i] = len(tgt)
        texts.append(txt)

    targets = torch.cat(targets_list, dim=0)
    return images, input_widths, targets, target_lengths, texts
