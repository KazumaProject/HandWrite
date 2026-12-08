"""Download SIL OFL 1.1 Japanese fonts from google/fonts and audit vocab coverage."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import struct
from pathlib import Path

import requests
import yaml

from vocab import load_vocab


def read_ttf_cmap(font_path: Path) -> set[int]:
    """Pure-Python TrueType/OpenType cmap parser (zero extra dependency) returning covered codepoints."""
    data = font_path.read_bytes()
    if len(data) < 12:
        return set()
    num_tables = struct.unpack_from(">H", data, 4)[0]
    cmap_offset = None
    for i in range(num_tables):
        tag = data[12 + i * 16 : 16 + i * 16]
        if tag == b"cmap":
            cmap_offset = struct.unpack_from(">I", data, 20 + i * 16)[0]
            break
    if cmap_offset is None:
        return set()

    num_subtables = struct.unpack_from(">H", data, cmap_offset + 2)[0]
    codepoints: set[int] = set()
    for i in range(num_subtables):
        rec_off = cmap_offset + 4 + i * 8
        platform_id, encoding_id, sub_rel = struct.unpack_from(">HHI", data, rec_off)
        sub_off = cmap_offset + sub_rel
        if sub_off + 2 > len(data):
            continue
        fmt = struct.unpack_from(">H", data, sub_off)[0]
        if fmt == 4:
            seg_count_x2 = struct.unpack_from(">H", data, sub_off + 6)[0]
            seg_count = seg_count_x2 // 2
            end_off = sub_off + 14
            start_off = end_off + seg_count_x2 + 2
            for s in range(seg_count):
                end_code = struct.unpack_from(">H", data, end_off + s * 2)[0]
                start_code = struct.unpack_from(">H", data, start_off + s * 2)[0]
                if start_code == 0xFFFF and end_code == 0xFFFF:
                    continue
                for cp in range(start_code, end_code + 1):
                    codepoints.add(cp)
        elif fmt == 12:
            num_groups = struct.unpack_from(">I", data, sub_off + 12)[0]
            grp_off = sub_off + 16
            for g in range(num_groups):
                start_cp, end_cp, _ = struct.unpack_from(">III", data, grp_off + g * 12)
                for cp in range(start_cp, min(end_cp + 1, 0x30000)):
                    codepoints.add(cp)
    return codepoints


def _download_one(base_url: str, entry: dict, out_dir: Path) -> dict:
    fid = entry["id"]
    rel = entry["path"]
    url = f"{base_url}/{rel}"
    dest = out_dir / f"{fid}.ttf"
    if not dest.is_file() or dest.stat().st_size < 10_000:
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
    return {"id": fid, "style": entry["style"], "license": entry["license"], "file": str(dest)}


def fetch_all_fonts(
    registry_path: Path = Path("data_pipeline/font_registry.yaml"),
    out_dir: Path = Path("data/fonts"),
    max_workers: int = 6,
) -> list[dict]:
    cfg = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    base_url = cfg["base_url"].rstrip("/")
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = load_vocab()
    vocab_cps = {ord(ch) for ch in vocab.all_chars()}

    results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_download_one, base_url, e, out_dir) for e in cfg["fonts"]]
        for fut, entry in zip(futs, cfg["fonts"]):
            try:
                info = fut.result()
                cps = read_ttf_cmap(Path(info["file"]))
                covered = len(vocab_cps & cps)
                info["vocab_covered"] = covered
                info["vocab_ratio"] = round(covered / len(vocab_cps), 4)
                info["size_mb"] = round(Path(info["file"]).stat().st_size / (1024 * 1024), 2)
                results.append(info)
                print(
                    f"[OK] {info['id']:18s} ({info['style']:20s}) "
                    f"cov={covered:4d}/{len(vocab_cps)} ({info['vocab_ratio']*100:5.1f}%) "
                    f"size={info['size_mb']:.2f}MB"
                )
            except Exception as exc:
                print(f"[FAIL] {entry['id']}: {exc}")

    manifest_path = out_dir / "font_manifest.json"
    manifest_path.write_text(
        json.dumps({"fonts": results}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch SIL OFL Japanese fonts for HandWrite")
    parser.add_argument("--registry", type=Path, default=Path("data_pipeline/font_registry.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/fonts"))
    args = parser.parse_args()
    fetch_all_fonts(args.registry, args.out_dir)
