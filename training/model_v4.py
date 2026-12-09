"""SumireVisualDualNet (V4 / SHW3) — Shared Dual-Head 2D Visual-Orientation Architecture.

Architecture (~2.73M params -> ~2.68 MB INT8 SHW3 + 0.37 MB SHLM v2 = ~3.05 MB total):
  Input: [B, 7, 48, W] ([ink, orient_0°, orient_45°, orient_90°, orient_135°, dx, dy])

  Shared Strong 2D Visual Backbone (~827K params, 2.7x stronger than V3, width-equivariant):
    Stage 1: Conv2d(7 -> 32, 3x3, s=(2,2))                        -> [B, 32, 24, W/2]
    Stage 2: MBConv(32 -> 64, k=3, s=(2,2)) + MBConvRes(64, k=3)  -> [B, 64, 12, W/4]
    Stage 3: MBConv(64 -> 160, k=3, s=(2,1)) + 2x MBConvRes(160)  -> [B, 160, 6, W/4]
    Stage 4: MBConv(160 -> 224, k=5, s=(2,1)) + 2x MBConvRes(224) -> [B, 224, 3, W/4]

  Path A — Single-Char 2D Spatial Pyramid Head (Direct 2D classification, skips BiGRU!):
    3 vertical bands avg (top/mid/bot) + 2 horizontal bands avg (left/right) + global max
    -> [B, 6 * 224 = 1344] -> Linear(1344 -> 256) + LayerNorm + HardSwish
    -> SHARED classifier(256 -> 3,356)

  Path B — Multi-Char Sequence CTC Head (Horizontal continuous & virtual-unstacked):
    Stage 5: Conv2d(224 -> 256, 3x1, p=0) -> [B, T=W/4, 256]
    Stage 6: 2-Layer BiGRU(256 -> 128/dir = 256)
    -> Blank-Gate(256 -> 1) + SHARED classifier(256 -> 3,356)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.model_v3 import ConvBNAct


class MBConvBlock(nn.Module):
    """Inverted-Residual Depthwise-Separable 2D Conv block (BN-fusable, width-equivariant)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int | tuple[int, int] = 1,
        expand_ratio: int = 2,
        residual: bool = False,
    ) -> None:
        super().__init__()
        self.residual = residual and (in_ch == out_ch) and (stride == 1 or stride == (1, 1))
        mid_ch = in_ch * expand_ratio
        pad = kernel_size // 2

        self.expand = ConvBNAct(in_ch, mid_ch, kernel_size=1, stride=1, padding=0)
        self.dw = ConvBNAct(
            mid_ch,
            mid_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            groups=mid_ch,
        )
        # Linear bottleneck projection (no final activation before residual add)
        self.project_conv = nn.Conv2d(mid_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.project_bn = nn.BatchNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.expand(x)
        h = self.dw(h)
        h = self.project_bn(self.project_conv(h))
        if self.residual:
            return h + x
        return h


class SumireVisualDualNet(nn.Module):
    """V4 Shared Dual-Head 2D Visual Network for Single-Char + Horizontal + Unstacked Writing."""

    def __init__(
        self,
        num_classes: int = 3356,
        in_channels: int = 7,
        c3: int = 160,
        c4: int = 224,
        gru_hidden: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.c3 = c3
        self.c4 = c4
        self.gru_hidden = gru_hidden
        self.seq_dim = gru_hidden * 2  # 256

        # Shared 2D Visual Backbone
        self.stage1 = ConvBNAct(in_channels, 32, kernel_size=3, stride=(2, 2), padding=1)
        self.stage2 = nn.Sequential(
            MBConvBlock(32, 64, kernel_size=3, stride=(2, 2), expand_ratio=2, residual=False),
            MBConvBlock(64, 64, kernel_size=3, stride=(1, 1), expand_ratio=2, residual=True),
        )
        self.stage3 = nn.Sequential(
            MBConvBlock(64, c3, kernel_size=3, stride=(2, 1), expand_ratio=2, residual=False),
            MBConvBlock(c3, c3, kernel_size=3, stride=(1, 1), expand_ratio=2, residual=True),
            MBConvBlock(c3, c3, kernel_size=3, stride=(1, 1), expand_ratio=2, residual=True),
        )
        self.stage4 = nn.Sequential(
            MBConvBlock(c3, c4, kernel_size=5, stride=(2, 1), expand_ratio=2, residual=False),
            MBConvBlock(c4, c4, kernel_size=5, stride=(1, 1), expand_ratio=2, residual=True),
            MBConvBlock(c4, c4, kernel_size=5, stride=(1, 1), expand_ratio=2, residual=True),
        )

        # Path A: Single-Char 2D Spatial Pyramid Head (3 vertical + 2 horizontal + 1 global max = 6 * c4)
        self.single_proj = nn.Sequential(
            nn.Linear(6 * c4, self.seq_dim),
            nn.LayerNorm(self.seq_dim),
            nn.Hardswish(inplace=True),
            nn.Dropout(dropout),
        )

        # Path B: Multi-Char Sequence CTC Head
        self.stage5 = ConvBNAct(c4, self.seq_dim, kernel_size=(3, 1), stride=(1, 1), padding=(0, 0))
        self.feat_drop = nn.Dropout(dropout)
        self.rnn = nn.GRU(
            input_size=self.seq_dim,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.head_drop = nn.Dropout(dropout)
        self.blank_gate = nn.Linear(self.seq_dim, 1)

        # Shared 3,356-class classifier (zero duplicated weight matrix!)
        self.classifier = nn.Linear(self.seq_dim, num_classes)

    @staticmethod
    def width_to_frames(widths: torch.Tensor) -> torch.Tensor:
        return torch.div(widths, 4, rounding_mode="floor").clamp(min=1)

    def extract_2d_features(self, images: torch.Tensor) -> torch.Tensor:
        x = self.stage1(images)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)  # [B, c4, 3, W/4]
        return x

    def forward_single_head(
        self,
        feat_2d: torch.Tensor,
        out_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute direct 2D Spatial Pyramid classification logits [B, num_classes] without padding leakage."""
        bsz, c, h, t_max = feat_2d.shape
        assert h == 3, f"Expected H=3 after stage4, got {h}"
        pooled_list: list[torch.Tensor] = []
        for i in range(bsz):
            ti = max(1, min(t_max, int(out_lengths[i].item())))
            f = feat_2d[i, :, :, :ti]  # [c, 3, ti]
            # 3 vertical bands (top, middle, bottom)
            v0 = f[:, 0, :].mean(dim=-1)
            v1 = f[:, 1, :].mean(dim=-1)
            v2 = f[:, 2, :].mean(dim=-1)
            # 2 horizontal bands (left radical, right radical)
            mid = max(1, ti // 2)
            h_left = f[:, :, :mid].mean(dim=(1, 2))
            h_right = f[:, :, mid:].mean(dim=(1, 2)) if mid < ti else h_left
            # Global max over (3, ti) — captures small dots & tight loops!
            g_max = f.amax(dim=(1, 2))
            pooled_list.append(torch.cat([v0, v1, v2, h_left, h_right, g_max], dim=0))

        pooled = torch.stack(pooled_list, dim=0)  # [B, 6*c4]
        emb = self.single_proj(pooled)
        return self.classifier(emb)

    def forward_ctc_head(
        self,
        feat_2d: torch.Tensor,
        out_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute CTC log_probs [B, T, num_classes] and blank_gate_logits [B, T]."""
        x = self.stage5(feat_2d).squeeze(2).transpose(1, 2).contiguous()  # [B, T, 256]
        x = self.feat_drop(x)
        t_max = x.shape[1]
        clamped = out_lengths.clamp(min=1, max=t_max)

        if x.shape[0] == 1 and int(clamped[0].item()) == t_max:
            h, _ = self.rnn(x)
        else:
            packed = nn.utils.rnn.pack_padded_sequence(
                x, clamped.cpu(), batch_first=True, enforce_sorted=False
            )
            rnn_out, _ = self.rnn(packed)
            h, _ = nn.utils.rnn.pad_packed_sequence(rnn_out, batch_first=True, total_length=t_max)

        h = self.head_drop(h)
        gate_logits = self.blank_gate(h).squeeze(-1)
        log_probs = F.log_softmax(self.classifier(h), dim=-1)
        return log_probs, gate_logits

    def forward(
        self,
        images: torch.Tensor,
        input_widths: torch.Tensor | None = None,
        run_single_head: bool = True,
        run_ctc_head: bool = True,
    ) -> dict[str, torch.Tensor]:
        feat_2d = self.extract_2d_features(images)
        t_max = feat_2d.shape[3]
        if input_widths is not None:
            out_lengths = self.width_to_frames(input_widths).clamp(min=1, max=t_max)
        else:
            out_lengths = torch.full((images.shape[0],), t_max, dtype=torch.long, device=images.device)

        out: dict[str, torch.Tensor] = {"out_lengths": out_lengths}
        if run_single_head:
            out["single_logits"] = self.forward_single_head(feat_2d, out_lengths)
        if run_ctc_head:
            log_probs, gate_logits = self.forward_ctc_head(feat_2d, out_lengths)
            out["log_probs"] = log_probs
            out["blank_gate_logits"] = gate_logits
        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def estimate_shw3_int8_mb(self) -> float:
        total_w = sum(p.numel() for name, p in self.named_parameters() if "_bn." not in name and ".bn." not in name)
        return (total_w + 65_000) / (1024.0 * 1024.0)
