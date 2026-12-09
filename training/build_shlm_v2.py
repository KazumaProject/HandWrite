"""Build real-world Japanese SHLM v2 (~380-400 KB) & modern phrase corpus from Mozc OSS (BSD-3-Clause).

Sources (100% Apache-2.0 / MIT / F-Droid compatible):
  - Google Mozc `dictionary_oss/dictionary00.txt..09.txt` (BSD-3-Clause)
  - Built-in CC0 everyday smartphone IME seed sentences (`training/build_shlm.py`)
  - Optional Aozora Bunko Public Domain text files (`--corpus`)

Outputs:
  1. `outputs/sumire_handwrite_v3.shlm`: ~75,000 quantized char bigrams (~380 KB, SHLM v1 compatible)
     with smooth interpolated backoff (no harsh cliff penalty on unseen pairs).
  2. `data/processed/mozc_phrases_v3.txt`: top modern Japanese words/compounds (2-8 chars)
     for Phase 3 multi-character training (`--extra-corpus`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import struct
from collections import Counter
from pathlib import Path

import requests

from training.build_shlm import LOG_PROB_MAX, LOG_PROB_MIN, SEED_TEXTS, SHLM_MAGIC, SHLM_VERSION, _quantize_lp
from vocab import Vocab, load_vocab

MOZC_RAW_BASE = "https://raw.githubusercontent.com/google/mozc/master/src/data/dictionary_oss"
MOZC_FILES = [f"dictionary{i:02d}.txt" for i in range(10)]

# High-frequency Japanese particles / auxiliary glue to model natural phrase-level char transitions
COMMON_PARTICLES = ("は", "が", "を", "に", "で", "と", "の", "も", "へ", "か", "や", "ね", "よ", "な")


def fetch_mozc_dictionaries(cache_dir: Path) -> list[Path]:
    """Download Mozc BSD-3-Clause dictionary00..09.txt into local cache_dir."""
    cache_dir.mkdir(parents=True, exist_ok=True)

    def _get(fname: str) -> Path:
        dest = cache_dir / fname
        if dest.is_file() and dest.stat().st_size > 50_000:
            return dest
        url = f"{MOZC_RAW_BASE}/{fname}"
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        dest.write_bytes(r.content)
        return dest

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        paths = list(ex.map(_get, MOZC_FILES))
    return paths


def parse_mozc_entries(dict_paths: list[Path], vocab: Vocab) -> list[tuple[str, int]]:
    """Parse Mozc TSV (reading, lid, rid, cost, surface) -> deduplicated (surface, min_cost)."""
    best_cost: dict[str, int] = {}
    for p in dict_paths:
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 5:
                    continue
                surface = parts[4].strip()
                if not surface or len(surface) > 12:
                    continue
                if not vocab.can_encode(surface):
                    continue
                try:
                    cost = int(parts[3])
                except ValueError:
                    continue
                prev = best_cost.get(surface)
                if prev is None or cost < prev:
                    best_cost[surface] = cost
    items = list(best_cost.items())
    items.sort(key=lambda kv: kv[1])  # lower cost = higher real-world frequency
    return items


def build_shlm_v2(
    vocab: Vocab,
    out_shlm: Path = Path("outputs/sumire_handwrite_v3.shlm"),
    out_phrases: Path = Path("data/processed/mozc_phrases_v3.txt"),
    cache_dir: Path = Path("data/raw/mozc_oss"),
    extra_corpora: list[Path] | None = None,
    max_bigrams: int = 75_000,
    max_phrases: int = 30_000,
) -> dict:
    print(f"[SHLMv2] Fetching/loading Mozc OSS dictionaries (BSD-3-Clause) -> {cache_dir}")
    dict_paths = fetch_mozc_dictionaries(cache_dir)
    entries = parse_mozc_entries(dict_paths, vocab)
    print(f"[SHLMv2] Parsed {len(entries):,} valid vocab surface forms from Mozc OSS")

    # Export top frequent modern 2..8 char words for V3 multi-char training
    phrases = [w for w, cost in entries if 2 <= len(w) <= 8 and cost <= 8500][:max_phrases]
    out_phrases.parent.mkdir(parents=True, exist_ok=True)
    out_phrases.write_text("\n".join(phrases) + "\n", encoding="utf-8")
    print(f"[SHLMv2] Wrote {len(phrases):,} training phrases -> {out_phrases}")

    unigram_counts: Counter[int] = Counter()
    bigram_counts: Counter[tuple[int, int]] = Counter()
    prev_totals: Counter[int] = Counter()

    def ingest_text(text: str, weight: float) -> None:
        prev_id = 0
        for ch in text:
            cid = vocab.char_to_id.get(ch)
            if cid is None:
                prev_id = 0
                continue
            unigram_counts[cid] += weight
            bigram_counts[(prev_id, cid)] += weight
            prev_totals[prev_id] += weight
            prev_id = cid

    # 1. Ingest Mozc words weighted smoothly by frequency cost:
    # Mozc cost ~ 2000 (ultra common) to 10000 (rare). Map via exp(-(cost - 3000) / 1600).
    for surface, cost in entries:
        if cost > 10_500:
            continue
        w = max(0.25, min(60.0, math.exp(-(cost - 3500.0) / 1400.0)))
        ingest_text(surface, weight=w)
        # Mild particle continuation for frequent nouns/words so phrases like 東京は / 時間で flow smoothly
        if len(surface) >= 2 and cost <= 5500:
            last_id = vocab.char_to_id[surface[-1]]
            p_w = w * 0.04
            for pt in COMMON_PARTICLES[:8]:
                pid = vocab.char_to_id.get(pt)
                if pid:
                    bigram_counts[(last_id, pid)] += p_w
                    prev_totals[last_id] += p_w

    # 2. Ingest built-in everyday IME seed sentences (modern conversational transitions)
    for line in SEED_TEXTS:
        ingest_text(line, weight=25.0)

    # 3. Optional additional Public Domain corpora (e.g., Aozora Bunko)
    if extra_corpora:
        for cp in extra_corpora:
            if not cp.is_file():
                continue
            with cp.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    s = line.strip()
                    if s:
                        ingest_text(s, weight=2.0)

    # 4. Smoothed unigram probabilities with gentle floor (prevents harsh -12 cliff!)
    V = vocab.num_classes
    total_u = sum(unigram_counts.values()) + V * 2.0
    unigram_p = [0.0] * V
    unigram_lp = [-9.2] * V
    unigram_lp[0] = 0.0
    for cid in range(1, V):
        p = (unigram_counts[cid] + 2.0) / total_u
        unigram_p[cid] = p
        # Clamp floor at -9.5 so rare valid characters are never harshly crushed
        unigram_lp[cid] = max(-9.5, min(LOG_PROB_MAX, math.log(p)))

    # 5. Select top `max_bigrams` with interpolated Kneser-Ney-like smoothing
    filtered = [
        ((prev_id, curr_id), cnt)
        for (prev_id, curr_id), cnt in bigram_counts.items()
        if cnt >= 1.0 and curr_id > 0
    ]
    filtered.sort(key=lambda kv: kv[1], reverse=True)
    filtered = filtered[:max_bigrams]

    packed_entries: list[tuple[int, int]] = []
    alpha_smooth = 8.0
    for (prev_id, curr_id), cnt in filtered:
        tot = prev_totals[prev_id]
        # Interpolate bigram MLE with unigram prior
        p_interp = (cnt + alpha_smooth * unigram_p[curr_id]) / (tot + alpha_smooth)
        lp = max(-10.0, min(LOG_PROB_MAX, math.log(max(p_interp, 1e-12))))
        key = ((prev_id & 0xFFFF) << 16) | (curr_id & 0xFFFF)
        packed_entries.append((key, _quantize_lp(lp)))

    packed_entries.sort(key=lambda kv: kv[0])

    buf = bytearray()
    buf += SHLM_MAGIC
    buf += struct.pack("<IIII", SHLM_VERSION, V, len(packed_entries), 0)
    buf += struct.pack(f"<{V}f", *unigram_lp)
    if packed_entries:
        buf += struct.pack(f"<{len(packed_entries)}I", *(k for k, _ in packed_entries))
        buf += bytes(q for _, q in packed_entries)

    out_shlm.parent.mkdir(parents=True, exist_ok=True)
    out_shlm.write_bytes(bytes(buf))
    info = {
        "output": str(out_shlm),
        "size_kb": round(len(buf) / 1024.0, 1),
        "num_bigrams": len(packed_entries),
        "phrases_exported": len(phrases),
    }
    print(f"[SHLMv2] Exported {out_shlm} ({info['size_kb']:.1f} KB, {len(packed_entries):,} bigrams)")
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build real Japanese SHLM v2 from Mozc OSS (BSD-3-Clause)")
    p.add_argument("--vocab", type=Path, default=Path("vocab/vocab_ja_v1.json"))
    p.add_argument("--out-shlm", type=Path, default=Path("outputs/sumire_handwrite_v3.shlm"))
    p.add_argument("--out-phrases", type=Path, default=Path("data/processed/mozc_phrases_v3.txt"))
    p.add_argument("--cache-dir", type=Path, default=Path("data/raw/mozc_oss"))
    p.add_argument("--corpus", type=Path, nargs="*", default=[])
    p.add_argument("--max-bigrams", type=int, default=75_000)
    args = p.parse_args()
    build_shlm_v2(
        vocab=load_vocab(args.vocab),
        out_shlm=args.out_shlm,
        out_phrases=args.out_phrases,
        cache_dir=args.cache_dir,
        extra_corpora=args.corpus,
        max_bigrams=args.max_bigrams,
    )
