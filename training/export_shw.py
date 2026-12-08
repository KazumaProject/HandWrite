"""Export trained SumireHandwriteNet to Sumire's compact SHW1 per-channel INT8 binary format.

Format mirrors `sumire_glide/sgm_tcn.cpp` (`SGM1`), extending it with:
  - Magic: "SHW1"
  - Embedded UTF-8 vocabulary table (self-contained single-file Android asset)
  - Per-channel symmetric INT8 quantization for all 2D/3D weight tensors
  - FP32 for small 1D biases, LayerNorm weights, and Blank-Gate
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import torch

from vocab import load_vocab

MAGIC = b"SHW1"
FORMAT_VERSION = 1
DTYPE_FP32 = 0
DTYPE_INT8_PER_CH = 1
BACKBONE_ID = {"tcn_bigru": 0, "tcn_mhsa": 1}


def quantize_per_channel_int8(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel (axis 0) INT8 quantization."""
    arr = np.asarray(arr, dtype=np.float32)
    out_ch = arr.shape[0]
    flat = arr.reshape(out_ch, -1)
    max_abs = np.max(np.abs(flat), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(flat / scales[:, None]), -127, 127).astype(np.int8)
    return q.reshape(arr.shape), scales


def export_checkpoint_to_shw(
    checkpoint_path: Path,
    vocab_path: Path,
    output_path: Path,
) -> dict:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    state = ckpt["model"]
    vocab = load_vocab(vocab_path)

    # Encode vocab table (tokens separated by \x00)
    vocab_blob = "\x00".join(vocab.tokens).encode("utf-8")

    dilations = list(cfg.get("tcn_dilations", [1, 2, 4, 8]))[: cfg["tcn_layers"]]
    tensor_items = [(k, v.detach().cpu().numpy()) for k, v in state.items()]

    buf = bytearray()
    # Header (44 bytes + dilations + vocab_blob)
    buf += MAGIC
    buf += struct.pack(
        "<IIIIIIIIIII",
        FORMAT_VERSION,
        int(cfg["input_dim"]),
        int(cfg["hidden_dim"]),
        int(cfg["tcn_layers"]),
        int(cfg["tcn_kernel_size"]),
        BACKBONE_ID[cfg["backbone"]],
        int(cfg["global_layers"]),
        int(cfg.get("num_heads", 4)),
        int(cfg["num_classes"]),
        len(tensor_items),
        len(vocab_blob),
    )
    for d in dilations:
        buf += struct.pack("<I", int(d))
    buf += vocab_blob

    int8_tensors = 0
    fp32_tensors = 0
    for name, arr in tensor_items:
        name_b = name.encode("utf-8")
        use_int8 = arr.ndim >= 2 and arr.size >= 256 and ("blank_gate" not in name)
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
            int8_tensors += 1
        else:
            buf += arr.astype("<f4").tobytes()
            fp32_tensors += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(buf))
    size_mb = len(buf) / (1024 * 1024)
    info = {
        "output": str(output_path),
        "bytes": len(buf),
        "size_mb": round(size_mb, 3),
        "int8_tensors": int8_tensors,
        "fp32_tensors": fp32_tensors,
        "num_classes": vocab.num_classes,
    }
    print(f"Exported SHW1: {output_path} ({size_mb:.2f} MB, {int8_tensors} INT8 + {fp32_tensors} FP32 tensors)")
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Export SumireHandwriteNet checkpoint to SHW1 binary")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--vocab", type=Path, default=Path("vocab/vocab_ja_v1.json"))
    p.add_argument("--out", type=Path, default=Path("outputs/sumire_handwrite_v1.shw"))
    args = p.parse_args()
    export_checkpoint_to_shw(args.ckpt, args.vocab, args.out)
