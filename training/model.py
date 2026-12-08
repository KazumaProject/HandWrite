"""SumireHandwriteNet: Ultra-lightweight Gboard-style Online Handwriting CTC Network.

Follows Sumire's `sumire_glide` C++17 + ARM NEON philosophy:
  1. Stride-2 Stem Conv1D + LayerNorm + SiLU (halves sequence length immediately)
  2. 4x Dilated Depthwise-Separable SwiGLU TCN blocks (identical math to `sgm_tcn.cpp`)
  3. Global Bidirectional Context Encoder (selectable for Phase 3 A/B comparison):
     - `tcn_bigru`: 2-layer BiGRU + linear projection (compact, super strong sequential bias)
     - `tcn_mhsa`:  2-layer Pre-Norm Multi-Head Self-Attention + SwiGLU FFN (Conformer-lite,
                    strongest on arbitrary stroke-order permutations)
  4. Blank-Gate (1-unit auxiliary head enabling ~70-80% early-skip of the 3,356-class GEMV
     on Android CPU) + Linear CTC classifier head.

Typical footprint at C=192, num_classes=3,356:
  - ~2.0M - 2.5M params -> ~2.2 - 2.7 MB per-channel INT8 `.shw` binary!
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.features import FEATURE_DIM


@dataclass
class ModelConfig:
    input_dim: int = FEATURE_DIM
    hidden_dim: int = 192
    tcn_layers: int = 4
    tcn_kernel_size: int = 5
    tcn_dilations: tuple[int, ...] = (1, 2, 4, 8)
    backbone: str = "tcn_bigru"  # "tcn_bigru" | "tcn_mhsa"
    global_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.10
    num_classes: int = 3356


class SwiGluTcnBlock(nn.Module):
    """Dilated Depthwise-Separable SwiGLU TCN block matching `sumire_glide/sgm_tcn.cpp`."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        pad = (kernel_size - 1) * dilation // 2
        self.dw_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=pad,
            dilation=dilation,
            groups=channels,
        )
        self.pw_in = nn.Linear(channels, channels * 2)
        self.pw_out = nn.Linear(channels, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        h = self.norm(x)
        h = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        a, b = self.pw_in(h).chunk(2, dim=-1)
        h = F.silu(a) * torch.sigmoid(b)
        h = self.drop(self.pw_out(h))
        return x + h


class MhsaSwiGluBlock(nn.Module):
    """Lightweight Pre-Norm Multi-Head Self-Attention + SwiGLU FFN block (Conformer-lite)."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn_in = nn.Linear(dim, dim * 4)
        self.ffn_out = nn.Linear(dim * 2, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop(attn_out)
        h2 = self.norm2(x)
        a, b = self.ffn_in(h2).chunk(2, dim=-1)
        x = x + self.drop(self.ffn_out(F.silu(a) * torch.sigmoid(b)))
        return x


class SumireHandwriteNet(nn.Module):
    """End-to-end online handwriting recognition CTC model."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        c = cfg.hidden_dim

        # Stride-2 stem halves sequence length while capturing local stroke shape
        self.stem_conv = nn.Conv1d(cfg.input_dim, c, kernel_size=5, stride=2, padding=2)
        self.stem_norm = nn.LayerNorm(c)

        dilations = cfg.tcn_dilations[: cfg.tcn_layers]
        self.tcn_blocks = nn.ModuleList([
            SwiGluTcnBlock(c, cfg.tcn_kernel_size, d, dropout=cfg.dropout)
            for d in dilations
        ])

        if cfg.backbone == "tcn_bigru":
            self.gru = nn.GRU(
                input_size=c,
                hidden_size=c,
                num_layers=cfg.global_layers,
                batch_first=True,
                bidirectional=True,
                dropout=cfg.dropout if cfg.global_layers > 1 else 0.0,
            )
            self.gru_proj = nn.Linear(c * 2, c)
            self.mhsa_blocks = None
        elif cfg.backbone == "tcn_mhsa":
            self.gru = None
            self.gru_proj = None
            self.mhsa_blocks = nn.ModuleList([
                MhsaSwiGluBlock(c, num_heads=cfg.num_heads, dropout=cfg.dropout)
                for _ in range(cfg.global_layers)
            ])
        else:
            raise ValueError(f"Unsupported backbone: {cfg.backbone}")

        self.final_norm = nn.LayerNorm(c)
        self.drop = nn.Dropout(cfg.dropout)
        # Auxiliary 1-unit Blank-Gate for Android CPU early-skip of 3,356-class output GEMV
        self.blank_gate = nn.Linear(c, 1)
        self.classifier = nn.Linear(c, cfg.num_classes)

    @staticmethod
    def output_lengths(input_lengths: torch.Tensor) -> torch.Tensor:
        """Exact output frame length after stride-2 stem (kernel=5, pad=2)."""
        return (input_lengths + 1) // 2

    def forward(
        self,
        feats: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            feats: [B, T, input_dim]
            lengths: optional [B] int64 lengths before padding

        Returns:
            log_probs: [B, T', num_classes]
            blank_gate_logits: [B, T']
            out_lengths: [B]
        """
        B, T, _ = feats.shape
        if lengths is None:
            lengths = torch.full((B,), T, dtype=torch.long, device=feats.device)

        h = self.stem_conv(feats.transpose(1, 2)).transpose(1, 2)  # [B, T', C]
        h = F.silu(self.stem_norm(h))
        out_lengths = self.output_lengths(lengths).clamp(min=1, max=h.shape[1])

        for blk in self.tcn_blocks:
            h = blk(h)

        if self.gru is not None:
            # Pack padded sequences for exact BiGRU masking (works on CUDA/CPU; on MPS run directly)
            if h.device.type == "mps":
                gru_out, _ = self.gru(h)
            else:
                packed = nn.utils.rnn.pack_padded_sequence(
                    h, out_lengths.cpu(), batch_first=True, enforce_sorted=False
                )
                packed_out, _ = self.gru(packed)
                gru_out, _ = nn.utils.rnn.pad_packed_sequence(
                    packed_out, batch_first=True, total_length=h.shape[1]
                )
            h = h + self.drop(self.gru_proj(gru_out))
        else:
            t_prime = h.shape[1]
            pad_mask = torch.arange(t_prime, device=h.device)[None, :] >= out_lengths[:, None]
            for blk in self.mhsa_blocks:
                h = blk(h, key_padding_mask=pad_mask)

        h = self.final_norm(h)
        blank_gate_logits = self.blank_gate(h).squeeze(-1)  # [B, T']
        logits = self.classifier(self.drop(h))              # [B, T', V]
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs, blank_gate_logits, out_lengths

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
