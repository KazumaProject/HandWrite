"""Build the unified 3,355-character canonical stroke bank (Phase 0 output).

Combines:
- Canonical human-handwritten strokes for Hiragana & Katakana (175 chars)
- Canonical human-handwritten strokes for ASCII digits, Latin, and symbols
- GlyphWiki KAGE Japanese (-j) centerline strokes for all 3,065+ Kanji & CJK marks

Produces:
- data/processed/base_strokes_v1.json
- data/processed/stroke_audit_gallery.html
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data_pipeline.canonical_ascii import build_canonical_ascii_and_symbols
from data_pipeline.canonical_kana import build_canonical_kana
from data_pipeline.glyphwiki_parser import GlyphWikiDB
from data_pipeline.visualize import build_gallery_html
from vocab import load_vocab


def build_base_stroke_bank(
    dump_path: Path,
    output_json: Path,
    gallery_html: Path | None = None,
    tar_path: Path | None = None,
    resample_step: float = 0.04,
) -> dict:
    vocab = load_vocab()
    db = GlyphWikiDB.from_dump(dump_path)
    if tar_path is None:
        candidate_tar = dump_path.parent / "dump.tar.gz"
        if candidate_tar.is_file():
            tar_path = candidate_tar
    versioned_loaded = 0
    if tar_path is not None and tar_path.is_file():
        roots = [
            g
            for ch in vocab.all_chars()
            if (g := db.resolve_char_glyph_name(ch)) is not None
        ]
        cache_path = output_json.parent / "glyphwiki_versioned_refs.json"
        versioned_loaded = db.load_versioned_refs_from_tar(
            tar_path, root_names=roots, cache_path=cache_path
        )
    kana_map = build_canonical_kana(resample_step=resample_step)
    ascii_map = build_canonical_ascii_and_symbols(resample_step=resample_step)

    chars_out: dict[str, dict] = {}
    missing: list[str] = []
    anomalies: list[tuple[str, str]] = []
    source_counts = {"canonical_kana": 0, "canonical_ascii": 0, "glyphwiki": 0}

    for ch in vocab.all_chars():
        if ch in kana_map:
            strokes = kana_map[ch]
            src = "canonical_kana"
            glyph_id = f"kana:{ch}"
        elif ch in ascii_map:
            strokes = ascii_map[ch]
            src = "canonical_ascii"
            glyph_id = f"ascii:{ch}"
        else:
            glyph_id, strokes = db.extract_char_strokes(ch, resample_step=resample_step)
            src = "glyphwiki"
            if not strokes:
                missing.append(ch)
                continue

        # Quality audit checks
        all_pts = np.concatenate(strokes, axis=0)
        if not np.all(np.isfinite(all_pts)):
            anomalies.append((ch, "non-finite coordinates"))
            continue
        min_v = float(all_pts.min())
        max_v = float(all_pts.max())
        if min_v < -0.5 or max_v > 1.5:
            anomalies.append((ch, f"out-of-bounds [{min_v:.2f}, {max_v:.2f}]"))
        if len(strokes) > 40:
            anomalies.append((ch, f"high stroke count ({len(strokes)})"))

        source_counts[src] += 1
        chars_out[ch] = {
            "source": src,
            "glyph": glyph_id,
            "strokes": [
                [[round(float(x), 4), round(float(y), 4)] for x, y in st]
                for st in strokes
            ],
        }

    summary = {
        "vocab_version": vocab.version,
        "total_chars": len(vocab.all_chars()),
        "extracted": len(chars_out),
        "missing_count": len(missing),
        "missing_chars": missing,
        "source_counts": source_counts,
        "versioned_refs_loaded": versioned_loaded,
        "anomaly_count": len(anomalies),
        "anomalies": anomalies[:50],
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps({"summary": summary, "chars": chars_out}, ensure_ascii=False),
        encoding="utf-8",
    )

    if gallery_html is not None:
        sample_chars = list(
            "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんがぎぱっゃ"
            "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲンガパッー"
            "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
            "。、・「」『』！？ー〜…々〆〇〒￥→←↑↓"
            "一二三四五六七八九十口日明木林森火山川水天地人大小中上下左右"
            "東京日本京都大阪北海道沖縄学校会社電話時間今日明日天気晴雨雪"
            "漢字手書認識軽量高速公開感謝素敵綺麗挨拶曖昧鬱誰鍵麺餅椅"
            "ロ口カ力ー一ツシソン0O〇1lI|"
        )
        # Deduplicate while preserving order
        seen: set[str] = set()
        unique_samples = [c for c in sample_chars if not (c in seen or seen.add(c))]
        build_gallery_html(output_json, unique_samples, gallery_html)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build unified base stroke bank")
    parser.add_argument("--dump", type=Path, default=Path("data/raw/dump_newest_only.txt"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/base_strokes_v1.json"))
    parser.add_argument("--gallery", type=Path, default=Path("data/processed/stroke_audit_gallery.html"))
    parser.add_argument("--step", type=float, default=0.04)
    args = parser.parse_args()

    stats = build_base_stroke_bank(args.dump, args.output, args.gallery, resample_step=args.step)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
