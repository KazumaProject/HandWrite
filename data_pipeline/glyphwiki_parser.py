"""GlyphWiki KAGE format parser and centerline stroke extractor.

GlyphWiki data is released under the permissive GlyphWiki Data License
(unlimited commercial/non-commercial use, modification, and redistribution).

This module parses `dump_newest_only.txt`, resolves Japanese (-j) and Unicode
glyph definitions recursively, extracts ordered centerline polylines for all
KAGE stroke primitives (1, 2, 3, 4, 6, 7, 99, 0), merges connected KAGE
sub-segments (e.g., ┐ corners and hiragana loops) into natural human strokes,
and normalizes coordinates into [0, 1] x [0, 1].
"""

from __future__ import annotations

import json
import math
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

KAGE_GRID_SIZE = 200.0
MAX_RECURSION_DEPTH = 16

# KAGE end/start connection shape codes (a3 = end shape, a2 = start shape)
KAGE_CONNECTED_ENDS = {13, 23, 32}
KAGE_CONNECTED_STARTS = {22, 27, 32}


@dataclass
class RawStroke:
    points: np.ndarray  # shape [N, 2] in KAGE [0, 200] coordinates
    stroke_type: int
    start_shape: int
    end_shape: int


def _sample_line(p0: tuple[float, float], p1: tuple[float, float], steps: int = 8) -> np.ndarray:
    t = np.linspace(0.0, 1.0, steps, dtype=np.float32)[:, None]
    a = np.array(p0, dtype=np.float32)[None, :]
    b = np.array(p1, dtype=np.float32)[None, :]
    return a * (1.0 - t) + b * t


def _sample_quad_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    steps: int = 16,
) -> np.ndarray:
    t = np.linspace(0.0, 1.0, steps, dtype=np.float32)[:, None]
    u = 1.0 - t
    a = np.array(p0, dtype=np.float32)[None, :]
    b = np.array(p1, dtype=np.float32)[None, :]
    c = np.array(p2, dtype=np.float32)[None, :]
    return (u * u) * a + (2.0 * u * t) * b + (t * t) * c


def _sample_cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 20,
) -> np.ndarray:
    t = np.linspace(0.0, 1.0, steps, dtype=np.float32)[:, None]
    u = 1.0 - t
    a = np.array(p0, dtype=np.float32)[None, :]
    b = np.array(p1, dtype=np.float32)[None, :]
    c = np.array(p2, dtype=np.float32)[None, :]
    d = np.array(p3, dtype=np.float32)[None, :]
    return (u**3) * a + (3.0 * u**2 * t) * b + (3.0 * u * t**2) * c + (t**3) * d


def _sample_bent_stroke(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    corner_ratio: float,
    max_radius: float,
) -> np.ndarray:
    """Sample KAGE type 3 (ore/bent) or type 4 (otsu/wide bend) stroke."""
    v1x, v1y = p0[0] - p1[0], p0[1] - p1[1]
    v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
    d1 = math.hypot(v1x, v1y)
    d2 = math.hypot(v2x, v2y)
    if d1 < 1e-4 or d2 < 1e-4:
        return _sample_line(p0, p2, steps=10)

    r = min(d1 * corner_ratio, d2 * corner_ratio, max_radius)
    pin = (p1[0] + v1x * (r / d1), p1[1] + v1y * (r / d1))
    pout = (p1[0] + v2x * (r / d2), p1[1] + v2y * (r / d2))

    seg1 = _sample_line(p0, pin, steps=6)
    corner = _sample_quad_bezier(pin, p1, pout, steps=8)
    seg2 = _sample_line(pout, p2, steps=6)
    return np.concatenate([seg1[:-1], corner[:-1], seg2], axis=0)


def _apply_kage_transform(
    strokes: list[RawStroke],
    op: int,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> list[RawStroke]:
    """Apply KAGE type 0 flip/rotate directive to strokes inside [x1,y1,x2,y2]."""
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    out: list[RawStroke] = []
    for st in strokes:
        pts = st.points.copy()
        in_box = (
            (pts[:, 0] >= x1 - 1e-3)
            & (pts[:, 0] <= x2 + 1e-3)
            & (pts[:, 1] >= y1 - 1e-3)
            & (pts[:, 1] <= y2 + 1e-3)
        )
        if np.any(in_box):
            sub = pts[in_box]
            if op == 97:  # vertical flip
                sub[:, 1] = 2.0 * cy - sub[:, 1]
            elif op == 98:  # horizontal flip
                sub[:, 0] = 2.0 * cx - sub[:, 0]
            elif op == 99:  # 90 deg CW around center
                dx = sub[:, 0] - cx
                dy = sub[:, 1] - cy
                sub[:, 0] = cx - dy
                sub[:, 1] = cy + dx
            pts[in_box] = sub
        out.append(RawStroke(pts, st.stroke_type, st.start_shape, st.end_shape))
    return out


class GlyphWikiDB:
    """In-memory index of GlyphWiki KAGE glyph definitions."""

    def __init__(self, entries: dict[str, str]) -> None:
        self.entries = entries

    @classmethod
    def from_dump(
        cls,
        dump_path: str | Path,
        tar_path: str | Path | None = None,
        extra_entries: dict[str, str] | None = None,
    ) -> "GlyphWikiDB":
        entries: dict[str, str] = {}
        with open(dump_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if "|" not in line:
                    continue
                parts = line.split("|")
                if len(parts) < 3:
                    continue
                name = parts[0].strip()
                if not name or name == "name" or name.startswith("-"):
                    continue
                data = parts[2].strip()
                if data:
                    entries[name] = data
        if extra_entries:
            entries.update(extra_entries)
        db = cls(entries)
        if tar_path is not None and Path(tar_path).is_file():
            db.load_versioned_refs_from_tar(tar_path)
        return db

    def collect_missing_versioned_refs(self, root_names: Iterable[str]) -> set[str]:
        """Recursively collect all `name@version` component references not in self.entries."""
        needed: set[str] = set()
        visited: set[str] = set()

        def walk(gname: str, depth: int) -> None:
            if depth > MAX_RECURSION_DEPTH or gname in visited:
                return
            visited.add(gname)
            raw = self.entries.get(gname)
            if not raw and "@" in gname:
                needed.add(gname)
                raw = self.entries.get(gname.split("@", 1)[0])
            if not raw:
                return
            for elem in raw.split("$"):
                fields = elem.strip().split(":")
                if len(fields) >= 8 and fields[0].isdigit() and int(fields[0]) % 100 == 99:
                    ref = fields[7].strip()
                    if "@" in ref and ref not in self.entries:
                        needed.add(ref)
                    walk(ref, depth + 1)

        for rn in root_names:
            walk(rn, 0)
        return needed

    def load_versioned_refs_from_tar(
        self,
        tar_path: str | Path,
        root_names: Iterable[str] | None = None,
        cache_path: str | Path | None = None,
    ) -> int:
        """Load exact `name@version` definitions from `dump_all_versions.txt` inside dump.tar.gz."""
        if cache_path is not None and Path(cache_path).is_file():
            cached = json.loads(Path(cache_path).read_text(encoding="utf-8"))
            self.entries.update(cached)
            return len(cached)

        roots = list(root_names) if root_names is not None else list(self.entries.keys())
        needed = self.collect_missing_versioned_refs(roots)
        if not needed:
            return 0

        found: dict[str, str] = {}
        # Up to 2 passes to catch nested @version refs inside versioned components
        for _ in range(2):
            missing_now = needed - set(found.keys())
            if not missing_now:
                break
            with tarfile.open(tar_path, "r:gz") as tf:
                member = tf.getmember("dump_all_versions.txt")
                f = tf.extractfile(member)
                if f is None:
                    break
                for raw_line in f:
                    if b"@" not in raw_line or b"|" not in raw_line:
                        continue
                    line = raw_line.decode("utf-8", errors="replace")
                    parts = line.split("|")
                    if len(parts) < 3:
                        continue
                    name = parts[0].strip().replace("\\@", "@")
                    if name in missing_now:
                        data = parts[2].strip()
                        if data:
                            found[name] = data
                            for elem in data.split("$"):
                                flds = elem.strip().split(":")
                                if len(flds) >= 8 and flds[0].isdigit() and int(flds[0]) % 100 == 99:
                                    sub_ref = flds[7].strip()
                                    if "@" in sub_ref and sub_ref not in self.entries:
                                        needed.add(sub_ref)
                            if len(found) == len(needed):
                                break

        self.entries.update(found)
        if cache_path is not None:
            cp = Path(cache_path)
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
        return len(found)

    def resolve_char_glyph_name(self, ch: str) -> str | None:
        """Pick the best Japanese glyph name for a character."""
        cp = ord(ch)
        hex_code = f"{cp:04x}"
        candidates = [
            f"u{hex_code}-j",
            f"u{hex_code}",
            f"u{hex_code}-g",
            f"u{hex_code}-t",
        ]
        # ASCII printable characters often appear in fullwidth form in GlyphWiki
        if 0x21 <= cp <= 0x7E:
            fw_hex = f"{cp + 0xFEE0:04x}"
            candidates.extend([f"u{fw_hex}-j", f"u{fw_hex}"])
        for name in candidates:
            if name in self.entries:
                return name
        return None

    def extract_raw_strokes(self, glyph_name: str, depth: int = 0) -> list[RawStroke]:
        if depth > MAX_RECURSION_DEPTH:
            return []
        raw_def = self.entries.get(glyph_name)
        if not raw_def:
            return []

        strokes: list[RawStroke] = []
        for elem in raw_def.split("$"):
            elem = elem.strip()
            if not elem:
                continue
            fields = elem.split(":")
            try:
                cmd = int(fields[0])
            except ValueError:
                continue

            stroke_type = cmd % 100
            if stroke_type == 0:
                if len(fields) >= 7:
                    try:
                        op = int(fields[1])
                        x1, y1, x2, y2 = (float(fields[i]) for i in (3, 4, 5, 6))
                        strokes = _apply_kage_transform(strokes, op, x1, y1, x2, y2)
                    except ValueError:
                        pass
                continue

            if stroke_type == 99:
                if len(fields) < 8:
                    continue
                try:
                    x1, y1, x2, y2 = (float(fields[i]) for i in (3, 4, 5, 6))
                except ValueError:
                    continue
                ref_name = fields[7].strip()
                if ref_name not in self.entries and "@" in ref_name:
                    ref_name = ref_name.split("@", 1)[0]
                child_strokes = self.extract_raw_strokes(ref_name, depth + 1)
                sx = (x2 - x1) / KAGE_GRID_SIZE
                sy = (y2 - y1) / KAGE_GRID_SIZE
                for cst in child_strokes:
                    pts = cst.points.copy()
                    pts[:, 0] = x1 + pts[:, 0] * sx
                    pts[:, 1] = y1 + pts[:, 1] * sy
                    strokes.append(
                        RawStroke(pts, cst.stroke_type, cst.start_shape, cst.end_shape)
                    )
                continue

            # Primitive strokes: 1, 2, 3, 4, 6, 7
            try:
                a2 = int(fields[1]) if len(fields) > 1 else 0
                a3 = int(fields[2]) if len(fields) > 2 else 0
            except ValueError:
                a2, a3 = 0, 0

            if stroke_type == 1 and len(fields) >= 7:
                coords = [float(fields[i]) for i in range(3, 7)]
                pts = _sample_line((coords[0], coords[1]), (coords[2], coords[3]))
                strokes.append(RawStroke(pts, stroke_type, a2, a3))
            elif stroke_type == 2 and len(fields) >= 9:
                coords = [float(fields[i]) for i in range(3, 9)]
                pts = _sample_quad_bezier(
                    (coords[0], coords[1]),
                    (coords[2], coords[3]),
                    (coords[4], coords[5]),
                )
                strokes.append(RawStroke(pts, stroke_type, a2, a3))
            elif stroke_type == 3 and len(fields) >= 9:
                coords = [float(fields[i]) for i in range(3, 9)]
                pts = _sample_bent_stroke(
                    (coords[0], coords[1]),
                    (coords[2], coords[3]),
                    (coords[4], coords[5]),
                    corner_ratio=0.14,
                    max_radius=12.0,
                )
                strokes.append(RawStroke(pts, stroke_type, a2, a3))
            elif stroke_type == 4 and len(fields) >= 9:
                coords = [float(fields[i]) for i in range(3, 9)]
                pts = _sample_bent_stroke(
                    (coords[0], coords[1]),
                    (coords[2], coords[3]),
                    (coords[4], coords[5]),
                    corner_ratio=0.35,
                    max_radius=36.0,
                )
                strokes.append(RawStroke(pts, stroke_type, a2, a3))
            elif stroke_type == 6 and len(fields) >= 11:
                coords = [float(fields[i]) for i in range(3, 11)]
                pts = _sample_cubic_bezier(
                    (coords[0], coords[1]),
                    (coords[2], coords[3]),
                    (coords[4], coords[5]),
                    (coords[6], coords[7]),
                )
                strokes.append(RawStroke(pts, stroke_type, a2, a3))
            elif stroke_type == 7 and len(fields) >= 11:
                coords = [float(fields[i]) for i in range(3, 11)]
                seg1 = _sample_line((coords[0], coords[1]), (coords[2], coords[3]), steps=8)
                seg2 = _sample_quad_bezier(
                    (coords[2], coords[3]),
                    (coords[4], coords[5]),
                    (coords[6], coords[7]),
                    steps=14,
                )
                pts = np.concatenate([seg1[:-1], seg2], axis=0)
                strokes.append(RawStroke(pts, stroke_type, a2, a3))

        return strokes

    def extract_char_strokes(
        self,
        ch: str,
        merge_connected: bool = True,
        resample_step: float = 0.04,
    ) -> tuple[str | None, list[np.ndarray]]:
        """Extract normalized [0, 1] x [0, 1] polylines for a single character."""
        glyph_name = self.resolve_char_glyph_name(ch)
        if glyph_name is None:
            return None, []
        raw = self.extract_raw_strokes(glyph_name)
        if not raw:
            return glyph_name, []

        merged = merge_kage_strokes(raw) if merge_connected else [s.points for s in raw]
        normalized: list[np.ndarray] = []
        for pts in merged:
            norm = pts.astype(np.float32) / KAGE_GRID_SIZE
            if resample_step > 0.0:
                norm = resample_polyline(norm, step=resample_step)
            normalized.append(norm)
        return glyph_name, normalized


def merge_kage_strokes(raw_strokes: list[RawStroke]) -> list[np.ndarray]:
    """Merge consecutive KAGE primitives that represent one continuous human stroke.

    In KAGE, corners like ┐ (top-right of 口/日) and curved kana loops are often split
    across adjacent primitives whose endpoints coincide or carry connection flags.
    """
    if not raw_strokes:
        return []

    groups: list[list[RawStroke]] = [[raw_strokes[0]]]
    for cur in raw_strokes[1:]:
        prev = groups[-1][-1]
        dist = float(np.linalg.norm(prev.points[-1] - cur.points[0]))
        explicit_conn = (
            prev.end_shape in KAGE_CONNECTED_ENDS
            or cur.start_shape in KAGE_CONNECTED_STARTS
        )
        should_merge = (explicit_conn and dist <= 12.0) or (dist <= 3.5)
        if should_merge:
            groups[-1].append(cur)
        else:
            groups.append([cur])

    merged: list[np.ndarray] = []
    for grp in groups:
        if len(grp) == 1:
            merged.append(grp[0].points)
        else:
            pieces = [grp[0].points]
            for nxt in grp[1:]:
                pieces.append(nxt.points[1:] if len(nxt.points) > 1 else nxt.points)
            merged.append(np.concatenate(pieces, axis=0))
    return merged


def resample_polyline(pts: np.ndarray, step: float = 0.04, min_points: int = 3) -> np.ndarray:
    """Resample a 2D polyline to uniform arc-length spacing."""
    if len(pts) <= 1:
        return pts.astype(np.float32)

    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < 1e-6:
        return np.repeat(pts[:1], min_points, axis=0).astype(np.float32)

    n_out = max(min_points, int(math.ceil(total / step)) + 1)
    target = np.linspace(0.0, total, n_out, dtype=np.float32)
    rx = np.interp(target, cum, pts[:, 0]).astype(np.float32)
    ry = np.interp(target, cum, pts[:, 1]).astype(np.float32)
    return np.stack([rx, ry], axis=1)


def export_vocab_strokes(
    dump_path: str | Path,
    chars: Iterable[str],
    output_path: str | Path,
    resample_step: float = 0.04,
) -> dict:
    """Extract normalized strokes for all vocabulary characters and save JSON."""
    db = GlyphWikiDB.from_dump(dump_path)
    records: dict[str, dict] = {}
    missing: list[str] = []

    for ch in chars:
        glyph_name, strokes = db.extract_char_strokes(ch, resample_step=resample_step)
        if not strokes:
            missing.append(ch)
            continue
        records[ch] = {
            "glyph": glyph_name,
            "strokes": [
                [[round(float(x), 4), round(float(y), 4)] for x, y in st]
                for st in strokes
            ],
        }

    summary = {
        "total_requested": len(records) + len(missing),
        "extracted": len(records),
        "missing_count": len(missing),
        "missing_chars": missing,
    }
    payload = {"summary": summary, "chars": records}
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse
    from vocab import load_vocab

    parser = argparse.ArgumentParser(description="Extract KAGE strokes for Sumire HandWrite vocab")
    parser.add_argument("--dump", type=Path, default=Path("data/raw/dump_newest_only.txt"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/kage_strokes_v1.json"))
    parser.add_argument("--step", type=float, default=0.04)
    args = parser.parse_args()

    vocab = load_vocab()
    stats = export_vocab_strokes(args.dump, vocab.all_chars(), args.output, resample_step=args.step)
    print(f"Extracted {stats['extracted']}/{stats['total_requested']} characters")
    if stats["missing_chars"]:
        print(f"Missing ({stats['missing_count']}): {''.join(stats['missing_chars'][:100])}")
