"""Export trained SumireVisualCRNN (V3) checkpoint to compact SHW2 per-channel INT8 binary.

Binary layout ("SHW2", format_version = 2):
  - magic[4] = "SHW2"
  - Header (8 x u32 = 32 bytes):
      version (2), in_channels (1 or 3), raster_height (48), gru_hidden (160),
      num_classes (3356), num_tensors, vocab_bytes, reserved (0)
  - vocab_blob: UTF-8 tokens separated by '\0'
  - Tensors (all Conv2d+BatchNorm2d pre-fused into weight + bias!):
      u16 name_len, u8 dtype (0=FP32, 1=INT8_PER_CH), u8 ndim
      char name[name_len]
      u32 shape[ndim]
      if INT8_PER_CH: u32 num_scales, f32 scales[num_scales], i8 data[prod(shape)]
      if FP32: f32 data[prod(shape)]
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import torch

from training.export_shw import DTYPE_FP32, DTYPE_INT8_PER_CH, quantize_per_channel_int8
from training.model_v3 import ConvBNAct, DSConvBlock, SumireVisualCRNN, fuse_conv_bn_weights
from vocab import load_vocab

SHW2_MAGIC = b"SHW2"
SHW2_VERSION = 2


def extract_fused_state(model: SumireVisualCRNN) -> list[tuple[str, np.ndarray]]:
    """Fuse all Conv2d+BatchNorm2d layers and return ordered (name, float32 ndarray) list."""
    model.eval()
    tensors: list[tuple[str, np.ndarray]] = []

    def add_conv_bn(prefix: str, conv: torch.nn.Conv2d, bn: torch.nn.BatchNorm2d) -> None:
        w, b = fuse_conv_bn_weights(conv, bn)
        tensors.append((f"{prefix}.weight", w.cpu().numpy()))
        tensors.append((f"{prefix}.bias", b.cpu().numpy()))

    def add_ds_block(prefix: str, blk: DSConvBlock) -> None:
        add_conv_bn(f"{prefix}.dw", blk.dw.conv, blk.dw.bn)
        add_conv_bn(f"{prefix}.pw", blk.pw_conv, blk.pw_bn)

    add_conv_bn("stage1", model.stage1.conv, model.stage1.bn)
    for i, blk in enumerate(model.stage2):
        add_ds_block(f"stage2.{i}", blk)
    for i, blk in enumerate(model.stage3):
        add_ds_block(f"stage3.{i}", blk)
    for i, blk in enumerate(model.stage4):
        add_ds_block(f"stage4.{i}", blk)
    add_conv_bn("stage5", model.stage5.conv, model.stage5.bn)

    for k, v in model.rnn.state_dict().items():
        tensors.append((f"rnn.{k}", v.detach().cpu().float().numpy()))
    for k, v in model.blank_gate.state_dict().items():
        tensors.append((f"blank_gate.{k}", v.detach().cpu().float().numpy()))
    for k, v in model.classifier.state_dict().items():
        tensors.append((f"classifier.{k}", v.detach().cpu().float().numpy()))

    return tensors


def export_v3_to_shw2(
    checkpoint_path: Path,
    vocab_path: Path,
    output_path: Path,
) -> dict:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    vocab = load_vocab(vocab_path)

    in_channels = int(cfg.get("in_channels", 3))
    gru_hidden = int(cfg.get("gru_hidden", 160))
    num_classes = int(cfg.get("num_classes", vocab.num_classes))

    model = SumireVisualCRNN(
        num_classes=num_classes,
        in_channels=in_channels,
        gru_hidden=gru_hidden,
        dropout=0.0,
    )
    model.load_state_dict(ckpt["model_state"])
    tensors = extract_fused_state(model)

    vocab_blob = "\x00".join(vocab.tokens).encode("utf-8")

    buf = bytearray()
    buf += SHW2_MAGIC
    buf += struct.pack(
        "<IIIIIIII",
        SHW2_VERSION,
        in_channels,
        48,
        gru_hidden,
        num_classes,
        len(tensors),
        len(vocab_blob),
        0,
    )
    buf += vocab_blob

    int8_count = 0
    fp32_count = 0
    for name, arr in tensors:
        name_b = name.encode("utf-8")
        # Quantize large 2D/4D weights (except tiny depthwise/stage1 kernels or blank_gate)
        use_int8 = (
            arr.ndim >= 2
            and arr.size >= 1024
            and ("blank_gate" not in name)
            and (".dw." not in name)
            and ("stage1." not in name)
        )
        dtype = DTYPE_INT8_PER_CH if use_int8 else DTYPE_FP32
        buf += struct.pack("<HBB", len(name_b), dtype, arr.ndim)
        buf += name_b
        for s in arr.shape:
            buf += struct.pack("<I", int(s))

        if use_int8:
            q, scales = quantize_per_channel_int8(arr)
            buf += struct.pack("<I", len(scales))
            buf += scales.astype("<f4").tobytes()
            buf += q.tobytes()
            int8_count += 1
        else:
            buf += arr.astype("<f4").tobytes()
            fp32_count += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(buf))
    size_mb = len(buf) / (1024.0 * 1024.0)
    info = {
        "output": str(output_path),
        "bytes": len(buf),
        "size_mb": round(size_mb, 3),
        "int8_tensors": int8_count,
        "fp32_tensors": fp32_count,
        "in_channels": in_channels,
        "gru_hidden": gru_hidden,
        "num_classes": num_classes,
    }
    print(
        f"Exported SHW2: {output_path} ({size_mb:.2f} MB, {int8_count} INT8 + {fp32_count} FP32 fused tensors)"
    )
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Export SumireVisualCRNN V3 checkpoint to SHW2 binary")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--vocab", type=Path, default=Path("vocab/vocab_ja_v1.json"))
    p.add_argument("--out", type=Path, default=Path("outputs/sumire_handwrite_v3.shw"))
    args = p.parse_args()
    export_v3_to_shw2(args.ckpt, args.vocab, args.out)
