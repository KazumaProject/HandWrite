"""Extract true GlyphWiki KAGE radical component stroke-index groups for authentic kanji augmentation.

Maps each kanji in vocab_ja_v1.json to a list of stroke-index groups matching `base_strokes_v1.json`,
corresponding to its top-level KAGE components (e.g., 漢 -> 氵 + 艹 + 口 + 夫, 駅 -> 馬 + 尺).
Saved as compact `vocab/radical_groups_ja_v1.json` (~120 KB) so Colab & local training can apply
meaningful radical-level scaling, shifting, and tilt perturbations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data_pipeline.glyphwiki_parser import (
    GlyphWikiDB,
    KAGE_CONNECTED_ENDS,
    KAGE_CONNECTED_STARTS,
    KAGE_GRID_SIZE,
    RawStroke,
    merge_kage_strokes,
)
import numpy as np
from vocab import load_vocab


def extract_radical_groups(
    dump_path: Path = Path("data/raw/dump_newest_only.txt"),
    versioned_refs_path: Path = Path("data/processed/glyphwiki_versioned_refs.json"),
    base_strokes_path: Path = Path("data/processed/base_strokes_v1.json"),
    output_path: Path = Path("vocab/radical_groups_ja_v1.json"),
) -> dict[str, list[list[int]]]:
    vocab = load_vocab()
    base_raw = json.loads(base_strokes_path.read_text(encoding="utf-8"))["chars"]
    db = GlyphWikiDB.from_dump(dump_path)
    if versioned_refs_path.is_file():
        db.entries.update(json.loads(versioned_refs_path.read_text(encoding="utf-8")))

    result: dict[str, list[list[int]]] = {}
    matched = 0
    for ch in vocab.all_chars():
        entry = base_raw.get(ch)
        if not isinstance(entry, dict) or entry.get("source") != "glyphwiki":
            continue
        n_base = len(entry["strokes"])
        if n_base < 3:
            continue
        glyph_name = db.resolve_char_glyph_name(ch)
        if not glyph_name:
            continue
        raw_def = db.entries.get(glyph_name, "")
        if not raw_def:
            continue

        # Collect raw strokes tagged with their top-level KAGE component index
        tagged_raw = []
        comp_id = 0
        # If glyph is just a single 99: alias, unwrap one level to get actual radicals!
        elems = [e.strip() for e in raw_def.split("$") if e.strip()]
        if len(elems) == 1:
            flds = elems[0].split(":")
            if len(flds) >= 8 and flds[0].isdigit() and int(flds[0]) % 100 == 99:
                ref = flds[7].strip()
                if ref not in db.entries and "@" in ref:
                    ref = ref.split("@", 1)[0]
                if ref in db.entries:
                    elems = [e.strip() for e in db.entries[ref].split("$") if e.strip()]

        for elem in elems:
            fields = elem.split(":")
            if not fields[0].isdigit():
                continue
            st_type = int(fields[0]) % 100
            if st_type == 0:
                continue
            if st_type == 99 and len(fields) >= 8:
                ref = fields[7].strip()
                if ref not in db.entries and "@" in ref:
                    ref = ref.split("@", 1)[0]
                try:
                    x1, y1, x2, y2 = (float(fields[i]) for i in (3, 4, 5, 6))
                except ValueError:
                    continue
                sub = db.extract_raw_strokes(ref, depth=1)
                if sub:
                    sx = (x2 - x1) / KAGE_GRID_SIZE
                    sy = (y2 - y1) / KAGE_GRID_SIZE
                    for r in sub:
                        pts = r.points.copy()
                        pts[:, 0] = x1 + pts[:, 0] * sx
                        pts[:, 1] = y1 + pts[:, 1] * sy
                        tagged_raw.append((comp_id, RawStroke(pts, r.stroke_type, r.start_shape, r.end_shape)))
                    comp_id += 1
            else:
                # Primitive stroke directly at top level
                tmp_name = f"__tmp_{comp_id}"
                db.entries[tmp_name] = elem
                sub = db.extract_raw_strokes(tmp_name, depth=1)
                del db.entries[tmp_name]
                for r in sub:
                    tagged_raw.append((comp_id, r))
                comp_id += 1

        if not tagged_raw:
            continue

        raw_only = [r for _, r in tagged_raw]
        merged = merge_kage_strokes(raw_only)
        if len(merged) != n_base:
            continue

        # Exact same merge condition as merge_kage_strokes
        grp_comp_ids: list[int] = [tagged_raw[0][0]]
        prev_r = tagged_raw[0][1]
        for cid, cur_r in tagged_raw[1:]:
            dist = float(np.linalg.norm(prev_r.points[-1] - cur_r.points[0]))
            explicit_conn = (
                prev_r.end_shape in KAGE_CONNECTED_ENDS
                or cur_r.start_shape in KAGE_CONNECTED_STARTS
            )
            should_merge = (explicit_conn and dist <= 12.0) or (dist <= 3.5)
            if not should_merge:
                grp_comp_ids.append(cid)
            prev_r = cur_r

        if len(grp_comp_ids) != n_base:
            continue

        by_comp: dict[int, list[int]] = {}
        for s_idx, cid in enumerate(grp_comp_ids):
            by_comp.setdefault(cid, []).append(s_idx)

        groups = list(by_comp.values())
        if len(groups) >= 2:
            result[ch] = groups
            matched += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Extracted true radical groups for {matched} kanji -> {output_path} ({output_path.stat().st_size/1024:.1f} KB)")
    for sample in ("飛", "漢", "駅", "議", "鬱", "国", "東", "京"):
        print(f"  '{sample}': {result.get(sample)}")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dump", type=Path, default=Path("data/raw/dump_newest_only.txt"))
    p.add_argument("--out", type=Path, default=Path("vocab/radical_groups_ja_v1.json"))
    args = p.parse_args()
    extract_radical_groups(dump_path=args.dump, output_path=args.out)
