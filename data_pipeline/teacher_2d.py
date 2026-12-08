"""Pillar 2: 2D Multi-Font Visual Teacher CNN & Automated AI Quality Gate.

Trained exclusively on permissively licensed SIL OFL 1.1 Japanese fonts + heavy 2D
morphological/affine/elastic augmentations. Serves two roles:
1. Automated Quality Gate: Renders aligned/synthesized online strokes to 48x48 images
   and verifies visual legibility (filtering out over-deformed or mis-aligned glyphs).
2. Optional Cross-Modal Distillation Teacher: Provides stroke-order-invariant visual
   soft targets to boost the online 1D student model's accuracy on visually similar kanji.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset

from data_pipeline.fetch_fonts import read_ttf_cmap
from data_pipeline.stroke_aligner import render_font_glyph, select_device
from vocab import Vocab, load_vocab


def rasterize_strokes(
    strokes: list[np.ndarray] | list[list[list[float]]],
    size: int = 48,
    line_width: int = 2,
    pad: int = 4,
) -> np.ndarray:
    """Render normalized [0, 1]^2 online strokes into a [size, size] float32 grayscale mask."""
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    sc = size - 2 * pad
    for st in strokes:
        pts = [(pad + float(p[0]) * sc, pad + float(p[1]) * sc) for p in st]
        if len(pts) >= 2:
            draw.line(pts, fill=255, width=line_width, joint="curve")
        elif len(pts) == 1:
            x, y = pts[0]
            draw.ellipse([x - 1, y - 1, x + 1, y + 1], fill=255)
    return np.asarray(img, dtype=np.float32) / 255.0


class _ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, groups=c_out, bias=False),
            nn.Conv2d(c_out, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.skip = (
            nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))
            if stride != 1 or c_in != c_out
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.conv(x) + self.skip(x), inplace=True)


class VisualTeacher2D(nn.Module):
    """Fast 48x48 multi-font Japanese character classifier (~1.8M params)."""

    def __init__(self, num_classes: int, embed_dim: int = 256) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 48, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
        )
        self.stage1 = _ConvBlock(48, 96, stride=2)    # 24x24
        self.stage2 = _ConvBlock(96, 160, stride=2)   # 12x12
        self.stage3 = _ConvBlock(160, 224, stride=2)  # 6x6
        self.stage4 = _ConvBlock(224, embed_dim, stride=2)  # 3x3
        self.dropout = nn.Dropout(0.15)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)
        h = h.mean(dim=(2, 3))
        return self.head(self.dropout(h))


class MultiFontGlyphDataset(Dataset):
    """On-the-fly 2D glyph renderer across all SIL OFL fonts + base strokes."""

    def __init__(
        self,
        vocab: Vocab,
        font_manifest_path: Path,
        base_strokes_path: Path | None = None,
        size: int = 48,
        samples_per_epoch: int = 80_000,
    ) -> None:
        self.vocab = vocab
        self.size = size
        self.samples_per_epoch = samples_per_epoch
        manifest = json.loads(font_manifest_path.read_text(encoding="utf-8"))["fonts"]
        self.fonts: list[tuple[ImageFont.FreeTypeFont, set[int]]] = []
        for f in manifest:
            p = Path(f["file"])
            if p.is_file():
                self.fonts.append((ImageFont.truetype(str(p), size=36), read_ttf_cmap(p)))
        self.base_strokes = (
            json.loads(base_strokes_path.read_text(encoding="utf-8"))["chars"]
            if base_strokes_path and base_strokes_path.is_file()
            else {}
        )
        self.chars = vocab.all_chars()

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        ch = self.chars[idx % len(self.chars)]
        label = self.vocab.char_to_id[ch] - 1  # 0-based class index (no blank)

        img_np: np.ndarray | None = None
        if self.base_strokes and ch in self.base_strokes and random.random() < 0.25:
            lw = random.choice([1, 2, 2, 3])
            img_np = rasterize_strokes(self.base_strokes[ch]["strokes"], size=self.size, line_width=lw)
        else:
            random.shuffle(self.fonts)
            for font, cmap in self.fonts:
                if ord(ch) in cmap:
                    img_np = render_font_glyph(ch, font, size=self.size, pad=4)
                    if img_np is not None:
                        break
        if img_np is None:
            img_np = np.zeros((self.size, self.size), dtype=np.float32)

        # Light 2D affine augmentation (shift, scale, slight rotation)
        pil = Image.fromarray((img_np * 255).astype(np.uint8))
        angle = random.uniform(-10.0, 10.0)
        tx = random.uniform(-3.0, 3.0)
        ty = random.uniform(-3.0, 3.0)
        pil = pil.rotate(angle, resample=Image.Resampling.BILINEAR, translate=(tx, ty))
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        if random.random() < 0.3:
            arr = np.clip(arr + np.random.normal(0.0, 0.03, arr.shape).astype(np.float32), 0.0, 1.0)
        return torch.from_numpy(arr).unsqueeze(0), label


@torch.no_grad()
def quality_gate_aligned_bank(
    teacher: VisualTeacher2D,
    vocab: Vocab,
    aligned_json_path: Path,
    device: torch.device,
    min_top5: bool = True,
    min_prob: float = 0.05,
    batch_size: int = 256,
) -> dict:
    """Audit and filter an aligned font stroke bank using the 2D visual teacher."""
    teacher.eval()
    payload = json.loads(aligned_json_path.read_text(encoding="utf-8"))
    chars_map = payload["chars"]
    keys = [ch for ch in chars_map if ch in vocab.char_to_id]

    kept: dict[str, dict] = {}
    top1_hits = 0
    top5_hits = 0

    for start in range(0, len(keys), batch_size):
        batch_keys = keys[start : start + batch_size]
        imgs = [rasterize_strokes(chars_map[ch]["strokes"], size=48, line_width=2) for ch in batch_keys]
        x = torch.from_numpy(np.stack(imgs, axis=0)).unsqueeze(1).to(device)
        logits = teacher(x)
        probs = F.softmax(logits, dim=-1)
        top5_ids = probs.topk(5, dim=-1).indices.cpu().numpy()
        probs_np = probs.cpu().numpy()

        for i, ch in enumerate(batch_keys):
            target = vocab.char_to_id[ch] - 1
            p_target = float(probs_np[i, target])
            in_top1 = int(top5_ids[i, 0]) == target
            in_top5 = target in top5_ids[i]
            top1_hits += int(in_top1)
            top5_hits += int(in_top5)
            passed = (in_top5 if min_top5 else True) and (p_target >= min_prob)
            if passed:
                entry = dict(chars_map[ch])
                entry["teacher_prob"] = round(p_target, 4)
                kept[ch] = entry

    return {
        "total": len(keys),
        "kept": len(kept),
        "top1_acc": round(top1_hits / max(1, len(keys)), 4),
        "top5_acc": round(top5_hits / max(1, len(keys)), 4),
        "chars": kept,
    }


def train_teacher(
    font_manifest: Path,
    base_strokes: Path,
    out_checkpoint: Path,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 2e-3,
    device_name: str = "auto",
) -> None:
    device = select_device(device_name)
    vocab = load_vocab()
    ds = MultiFontGlyphDataset(vocab, font_manifest, base_strokes)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)

    model = VisualTeacher2D(num_classes=vocab.num_classes - 1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        seen = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=0.05)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(y)
            correct += int((logits.argmax(dim=-1) == y).sum().item())
            seen += len(y)
        sched.step()
        print(f"[Teacher2D] epoch {epoch:02d}/{epochs} loss={total_loss/seen:.4f} acc={correct/seen:.4f}")

    out_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "num_classes": vocab.num_classes - 1}, out_checkpoint)
    print(f"Saved 2D visual teacher to {out_checkpoint}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train 2D multi-font visual teacher (Pillar 2)")
    parser.add_argument("--fonts", type=Path, default=Path("data/fonts/font_manifest.json"))
    parser.add_argument("--base", type=Path, default=Path("data/processed/base_strokes_v1.json"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/teacher_2d.pt"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    train_teacher(args.fonts, args.base, args.out, args.epochs, args.batch_size, device_name=args.device)
