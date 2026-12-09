"""SumireVisualCRNN (V3 / SHW2) — Width-equivariant 2D Visual-Directional CRNN.

Architecture (verified ~2.25M params -> ~2.19 MB INT8 SHW2):
  Input:  [B, C_in, 48, W] (C_in = 3: [ink, dx, dy], or C_in = 1 for ablation)
  Stage 1: Conv2d(C_in -> 32, 3x3, s=(2,2)) + BN + HardSwish      -> [B, 32, 24, W/2]
  Stage 2: DSConv(32 -> 64, 3x3, s=(2,2)) + DSRes(64, 3x3)        -> [B, 64, 12, W/4]
  Stage 3: DSConv(64 -> 128, 3x3, s=(2,1)) + 2x DSRes(128, 3x3)   -> [B, 128, 6, W/4]
  Stage 4: DSConv(128 -> 192, 5x5, s=(2,1)) + 2x DSRes(192, 5x5)  -> [B, 192, 3, W/4]
  Stage 5: Conv2d(192 -> 256, 3x1, s=(1,1), p=0) + BN + HardSwish -> [B, 256, 1, W/4]
  Stage 6: 2-Layer BiGRU(256 -> 160/dir = 320)                    -> [B, T=W/4, 320]
  Gate:    Linear(320 -> 1) Blank-Gate                            -> [B, T]
  Head:    Linear(320 -> 3,356) CTC logits                        -> [B, T, 3356]

Strictly width-equivariant CNN (no global width pooling), and every BatchNorm folds
cleanly into its preceding Conv2d at SHW2 export time for zero-dependency C++17 NEON.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.Hardswish(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DSConvBlock(nn.Module):
    """Depthwise-Separable 2D Conv block with optional residual skip connection."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int | tuple[int, int] = 1,
        residual: bool = False,
    ) -> None:
        super().__init__()
        self.residual = residual and (in_ch == out_ch) and (stride == 1 or stride == (1, 1))
        pad = kernel_size // 2
        self.dw = ConvBNAct(
            in_ch,
            in_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            groups=in_ch,
        )
        self.pw_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_ch)
        self.pw_act = nn.Hardswish(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        h = self.pw_act(self.pw_bn(self.pw_conv(h)))
        if self.residual:
            h = h + x
        return h


def fuse_conv_bn_weights(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold BatchNorm2d into Conv2d (weight, bias) for export & C++17 parity."""
    w = conv.weight.detach().float()
    b = (
        conv.bias.detach().float()
        if conv.bias is not None
        else torch.zeros(w.shape[0], dtype=torch.float32, device=w.device)
    )
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    eps = bn.eps

    inv_std = torch.rsqrt(var + eps)
    scale = gamma * inv_std
    w_fused = w * scale.view(-1, 1, 1, 1)
    b_fused = (b - mean) * scale + beta
    return w_fused, b_fused


class SumireVisualCRNN(nn.Module):
    """V3 2D Visual-Directional CRNN for single, horizontal, and virtual-unstacked handwriting."""

    def __init__(
        self,
        num_classes: int = 3356,
        in_channels: int = 3,
        gru_hidden: int = 160,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.gru_hidden = gru_hidden
        self.seq_out_dim = gru_hidden * 2

        # Stage 1: [B, C, 48, W] -> [B, 32, 24, W/2]
        self.stage1 = ConvBNAct(in_channels, 32, kernel_size=3, stride=(2, 2), padding=1)

        # Stage 2: [B, 32, 24, W/2] -> [B, 64, 12, W/4]
        self.stage2 = nn.Sequential(
            DSConvBlock(32, 64, kernel_size=3, stride=(2, 2), residual=False),
            DSConvBlock(64, 64, kernel_size=3, stride=(1, 1), residual=True),
        )

        # Stage 3: [B, 64, 12, W/4] -> [B, 128, 6, W/4]
        self.stage3 = nn.Sequential(
            DSConvBlock(64, 128, kernel_size=3, stride=(2, 1), residual=False),
            DSConvBlock(128, 128, kernel_size=3, stride=(1, 1), residual=True),
            DSConvBlock(128, 128, kernel_size=3, stride=(1, 1), residual=True),
        )

        # Stage 4: [B, 128, 6, W/4] -> [B, 192, 3, W/4]
        self.stage4 = nn.Sequential(
            DSConvBlock(128, 192, kernel_size=5, stride=(2, 1), residual=False),
            DSConvBlock(192, 192, kernel_size=5, stride=(1, 1), residual=True),
            DSConvBlock(192, 192, kernel_size=5, stride=(1, 1), residual=True),
        )

        # Stage 5: Vertical-position-preserving collapse [B, 192, 3, W/4] -> [B, 256, 1, W/4]
        self.stage5 = ConvBNAct(192, 256, kernel_size=(3, 1), stride=(1, 1), padding=(0, 0))
        self.feat_drop = nn.Dropout(dropout)

        # Stage 6: 2-Layer Bidirectional GRU
        self.rnn = nn.GRU(
            input_size=256,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.head_drop = nn.Dropout(dropout)

        # Stage 7: Blank-Gate + Classifier
        self.blank_gate = nn.Linear(self.seq_out_dim, 1)
        self.classifier = nn.Linear(self.seq_out_dim, num_classes)

    @staticmethod
    def width_to_frames(widths: torch.Tensor) -> torch.Tensor:
        """Exact horizontal downsampling W -> W // 4."""
        return torch.div(widths, 4, rounding_mode="floor").clamp(min=1)

    def forward(
        self,
        images: torch.Tensor,
        input_widths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            images: [B, C_in, 48, W] float32
            input_widths: optional [B] int64 unpadded pixel widths

        Returns:
            log_probs: [B, T, num_classes]
            out_lengths: [B] int64
            blank_gate_logits: [B, T]
        """
        x = self.stage1(images)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)  # [B, 256, 1, T]
        x = x.squeeze(2).transpose(1, 2).contiguous()  # [B, T, 256]
        x = self.feat_drop(x)

        t_max = x.shape[1]
        if input_widths is not None:
            out_lengths = self.width_to_frames(input_widths).clamp(max=t_max)
            packed = nn.utils.rnn.pack_padded_sequence(
                x, out_lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            rnn_out, _ = self.rnn(packed)
            h, _ = nn.utils.rnn.pad_packed_sequence(rnn_out, batch_first=True, total_length=t_max)
        else:
            out_lengths = torch.full((x.shape[0],), t_max, dtype=torch.long, device=x.device)
            h, _ = self.rnn(x)

        h = self.head_drop(h)
        blank_gate_logits = self.blank_gate(h).squeeze(-1)
        logits = self.classifier(h)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs, out_lengths, blank_gate_logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def estimate_shw2_int8_mb(self) -> float:
        # Fused conv+BN removes BN params; weights = 1 byte, scales/biases/vocab ~ 45 KB
        total_w = sum(p.numel() for name, p in self.named_parameters() if "bn." not in name)
        return (total_w + 45_000) / (1024.0 * 1024.0)
