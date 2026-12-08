"""Build ultra-lightweight quantized Char-Bigram Language Model (`SHLM` v1).

Mirrors Sumire's `SLM1` format (`sumire_glide/slm_decoder.cpp`), optimized for
mixed Japanese (Kanji + Hiragana + Katakana + ASCII) online handwriting CTC decoding.

Binary layout ("SHLM" v1):
  - magic[4] = "SHLM"
  - u32 version = 1
  - u32 num_classes
  - u32 num_bigrams
  - u32 reserved = 0
  - f32 unigram_lp[num_classes]
  - u32 bigram_keys[num_bigrams]  (sorted ascending: (prev_id << 16) | curr_id, prev_id=0 is BOS)
  - u8  bigram_vals[num_bigrams]  (quantized log-prob in [-12.0, 0.0])
"""

from __future__ import annotations

import argparse
import math
import struct
from collections import Counter
from pathlib import Path

from data_pipeline.corpus_builder import BUILTIN_IME_PHRASES
from vocab import Vocab, load_vocab

SHLM_MAGIC = b"SHLM"
SHLM_VERSION = 1
LOG_PROB_MIN = -12.0
LOG_PROB_MAX = 0.0

# High-frequency everyday Japanese bigrams & word segments (CC0) to seed baseline LM
# even before ingesting an external large corpus on Colab.
SEED_TEXTS: tuple[str, ...] = BUILTIN_IME_PHRASES + (
    "おはようございます。今日もよろしくお願いします。",
    "ありがとうございます。大変助かりました。",
    "すみませんが、少し確認させてください。",
    "お疲れ様です。本日の会議資料を共有します。",
    "明日の天気は晴れ時々曇りの予報です。",
    "東京都渋谷区新宿区港区千代田区品川区目黒区世田谷区",
    "大阪府大阪市京都府京都市神奈川県横浜市愛知県名古屋市北海道札幌市福岡県福岡市沖縄県那覇市",
    "日本語の手書き文字認識モデルをオープンソースとして公開します。",
    "軽量で高速なオフライン手書き入力をスマートフォンで実現します。",
    "電車が遅れているため、到着が10分ほど遅れます。",
    "確認しました。了解です。承知しました。大丈夫です。",
    "今向かっています。もうすぐ着きます。少し待っていてください。",
    "ラーメン、カレーライス、うどん、そば、お寿司、焼き肉、コーヒー、サンドイッチ",
    "株式会社、営業部、開発部、担当者、電話番号、郵便番号、住所、氏名、日程調整",
    "月曜日、火曜日、水曜日、木曜日、金曜日、土曜日、日曜日、午前、午後、時間、分、秒",
    "春、夏、秋、冬、今年、来年、去年、今月、来月、先月、今週、来週、先週、今日、明日、昨日",
    "学校、会社、病院、銀行、郵便局、図書館、美術館、公園、駅、空港、ホテル、レストラン",
    "家族、両親、兄弟、姉妹、友達、同僚、先生、学生、子供、大人、男性、女性",
    "写真、動画、音楽、映画、小説、漫画、ゲーム、アニメ、ニュース、スポーツ、旅行",
    "パソコン、スマートフォン、キーボード、マウス、モニター、バッテリー、充電器、イヤホン",
    "Python, C++, Java, Kotlin, Android, Linux, macOS, GitHub, Google, Colab, PyTorch, ONNX, API, JSON, HTML, CSS, URL, HTTP, HTTPS, Wi-Fi, USB-C, AI, ML, OSS, CPU, GPU, RAM, SSD",
    "0123456789 100円 500円 1000円 2025年 2026年 12:30 18:00 30%OFF No.1 ver.1.0 v2.5",
)


def _quantize_lp(lp: float) -> int:
    clamped = max(LOG_PROB_MIN, min(LOG_PROB_MAX, lp))
    q = int(round(((clamped - LOG_PROB_MIN) / (LOG_PROB_MAX - LOG_PROB_MIN)) * 255.0))
    return max(0, min(255, q))


def _script_group(ch: str) -> str:
    cp = ord(ch)
    if 0x3041 <= cp <= 0x3096 or ch in ("ゝ", "ゞ"):
        return "hira"
    if 0x30A1 <= cp <= 0x30FA or ch in ("ー", "ヽ", "ヾ"):
        return "kata"
    if "0" <= ch <= "9":
        return "digit"
    if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
        return "latin"
    if 0x4E00 <= cp <= 0x9FFF:
        return "kanji"
    return "sym"


def build_shlm(
    vocab: Vocab,
    output_path: Path,
    corpus_paths: list[Path] | None = None,
    max_bigrams: int = 80_000,
    min_count: int = 1,
) -> dict:
    unigram_counts: Counter[int] = Counter()
    bigram_counts: Counter[tuple[int, int]] = Counter()
    prev_totals: Counter[int] = Counter()

    def ingest_text(text: str, weight: int = 1) -> None:
        prev_id = 0  # BOS
        for ch in text:
            cid = vocab.char_to_id.get(ch)
            if cid is None:
                prev_id = 0
                continue
            unigram_counts[cid] += weight
            bigram_counts[(prev_id, cid)] += weight
            prev_totals[prev_id] += weight
            prev_id = cid

    # 1. Always ingest built-in CC0 IME seed phrases
    for line in SEED_TEXTS:
        ingest_text(line, weight=4)

    # 2. Optional external permissive Japanese corpora (e.g., on Colab)
    if corpus_paths:
        for p in corpus_paths:
            if not p.is_file():
                continue
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    s = line.strip()
                    if s:
                        ingest_text(s, weight=1)

    # 3. Compute smoothed unigram log-probs
    V = vocab.num_classes
    total_u = sum(unigram_counts.values()) + V * 0.5
    unigram_lp = [LOG_PROB_MIN] * V
    unigram_lp[0] = 0.0
    for cid in range(1, V):
        p = (unigram_counts[cid] + 0.5) / total_u
        unigram_lp[cid] = max(LOG_PROB_MIN, min(LOG_PROB_MAX, math.log(p)))

    # 4. Keep top `max_bigrams` transitions with count >= min_count
    filtered = [
        ((prev_id, curr_id), cnt)
        for (prev_id, curr_id), cnt in bigram_counts.items()
        if cnt >= min_count and curr_id > 0
    ]
    filtered.sort(key=lambda kv: kv[1], reverse=True)
    filtered = filtered[:max_bigrams]

    entries: list[tuple[int, int]] = []
    for (prev_id, curr_id), cnt in filtered:
        denom = prev_totals[prev_id] + 4.0
        lp = math.log((cnt + 0.25) / denom)
        key = ((prev_id & 0xFFFF) << 16) | (curr_id & 0xFFFF)
        entries.append((key, _quantize_lp(lp)))

    entries.sort(key=lambda kv: kv[0])

    # Pack binary SHLM
    buf = bytearray()
    buf += SHLM_MAGIC
    buf += struct.pack("<IIII", SHLM_VERSION, V, len(entries), 0)
    buf += struct.pack(f"<{V}f", *unigram_lp)
    if entries:
        buf += struct.pack(f"<{len(entries)}I", *(k for k, _ in entries))
        buf += bytes(q for _, q in entries)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(buf))
    info = {
        "output": str(output_path),
        "bytes": len(buf),
        "size_kb": round(len(buf) / 1024.0, 1),
        "num_classes": V,
        "num_bigrams": len(entries),
    }
    print(f"Exported SHLM: {output_path} ({info['size_kb']:.1f} KB, {len(entries):,} bigrams)")
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build quantized Char-Bigram SHLM binary")
    p.add_argument("--vocab", type=Path, default=Path("vocab/vocab_ja_v1.json"))
    p.add_argument("--corpus", type=Path, nargs="*", default=[])
    p.add_argument("--out", type=Path, default=Path("outputs/sumire_handwrite_v1.shlm"))
    p.add_argument("--max-bigrams", type=int, default=80_000)
    p.add_argument("--min-count", type=int, default=1)
    args = p.parse_args()
    build_shlm(
        load_vocab(args.vocab),
        args.out,
        corpus_paths=args.corpus,
        max_bigrams=args.max_bigrams,
        min_count=args.min_count,
    )
