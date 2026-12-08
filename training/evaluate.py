"""Comprehensive end-to-end evaluator on strictly held-out unseen writers via C++17 NEON SHW1.

Evaluates the actual exported INT8 `.shw` binary through `libsumire_handwrite_c` so reported
accuracy and latency reflect exact on-device Android runtime behavior across:
  1. Unseen Writers Single Character (by script: Hiragana, Katakana, ASCII, Common & JIS1 Kanji)
  2. Unseen Writers Stroke-Order-Scrambled Single Character (robustness test)
  3. Unseen Writers Horizontal Continuous Japanese IME Phrases (CER, Exact Top-1/Top-5)
  4. Unseen Writers Overlapping Continuous Words (CER, Exact Top-1/Top-5)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from data_pipeline.corpus_builder import BUILTIN_IME_PHRASES, TextCurriculumSampler
from data_pipeline.sequence_composer import SequenceComposer
from data_pipeline.writer_synth import StrokePrototypeBank, WriterProfile, synthesize_char_strokes
from runtime.web_demo.server import NativeHandwriteBridge
from training.ctc_decoder import edit_distance
from vocab import Vocab, load_vocab

OVERLAP_TEST_WORDS = (
    "東京", "日本", "明日", "今日", "漢字", "手書", "時間", "天気", "電車", "会議",
    "渋谷", "新宿", "大阪", "京都", "横浜", "佐藤", "鈴木", "田中", "高橋", "山田",
    "晴れ", "雨", "雪", "桜", "海", "山", "川", "森", "学校", "会社",
    "ありがとう", "おはよう", "こんにちは", "大丈夫", "了解", "確認", "連絡", "準備",
    "ラーメン", "カレー", "コーヒー", "テスト", "モデル", "オフライン",
    "100円", "12:30", "2026年", "OK!", "AI", "OSS", "Wi-Fi", "USB",
)

COMMON_KANJI_SAMPLE = list(
    "一二三四五六七八九十百千万大小中上下左右前後内外東西南北"
    "日月火水木金土年時分秒今明昨朝昼夜春秋冬天気晴雨雪風雲海山川森"
    "人男女子供父母家族友達先生学生会社仕事電話手紙名前住所駅車道"
    "東京都大阪京都北海道沖縄日本国語英語漢字手書認識軽量高速公開"
    "見聞言話読思考知理解確認連絡準備完了修正更新追加削除保存共有"
    "食飲買売行来帰出入乗降立座歩走休寝起笑泣好愛感謝素敵綺麗誰鍵"
)


def _sample_heldout_writer(bank: StrokePrototypeBank, rng: random.Random, scramble_order: bool = False) -> WriterProfile:
    """Sample writer strictly from held-out font banks (indices 1..N-1), never bank 0."""
    if bank.num_banks > 1:
        idx = rng.randint(1, bank.num_banks - 1)
        idxs = (idx,)
        weights = (1.0,)
    else:
        idxs = (0,)
        weights = (1.0,)
    return WriterProfile(
        style_bank_indices=idxs,
        style_weights=weights,
        slant=rng.uniform(-0.14, 0.18),
        aspect_x=rng.uniform(0.84, 1.18),
        rot_rad=float(np.deg2rad(rng.uniform(-6.0, 6.0))),
        cursiveness=0.22 if rng.random() < 0.5 else 0.0,
        smooth_sigma=rng.uniform(0.2, 1.0),
        overshoot=rng.uniform(-0.02, 0.04),
        stroke_jitter=rng.uniform(0.010, 0.026),
        elastic_amp=rng.uniform(0.008, 0.030),
        swap_prob=0.55 if scramble_order else 0.08,
        reverse_prob=0.25 if scramble_order else 0.04,
        drop_minor_prob=0.04 if scramble_order else 0.0,
    )


def _eval_single_pool(
    bridge: NativeHandwriteBridge,
    bank: StrokePrototypeBank,
    chars: list[str],
    n_samples: int,
    seed: int,
    scramble_order: bool = False,
) -> dict:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    top1 = 0
    top5 = 0
    latencies: list[float] = []
    errors: list[dict] = []

    for _ in range(n_samples):
        ch = rng.choice(chars)
        prof = _sample_heldout_writer(bank, rng, scramble_order=scramble_order)
        sts = synthesize_char_strokes(bank, ch, prof, rng, np_rng, allow_order_aug=True)
        char_h = rng.uniform(0.45, 0.85)
        ox = rng.uniform(0.10, 1.10)
        oy = rng.uniform(0.06, max(0.07, 0.94 - char_h))
        ink = [[[(ox + float(x) * char_h), (oy + float(y) * char_h)] for x, y in s] for s in sts]

        cands, ms = bridge.recognize(ink, top_k=5)
        latencies.append(ms)
        texts = [c["text"] for c in cands]
        pred = texts[0] if texts else ""
        if pred == ch:
            top1 += 1
        elif len(errors) < 12:
            errors.append({"ref": ch, "pred": pred, "top5": texts})
        if ch in texts:
            top5 += 1

    return {
        "n": n_samples,
        "top1": round(top1 / max(1, n_samples), 4),
        "top5": round(top5 / max(1, n_samples), 4),
        "mean_ms": round(float(np.mean(latencies)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "sample_errors": errors,
    }


def _eval_sequence_mode(
    bridge: NativeHandwriteBridge,
    bank: StrokePrototypeBank,
    vocab: Vocab,
    phrases: list[str],
    mode: str,
    n_samples: int,
    seed: int,
) -> dict:
    composer = SequenceComposer(bank, vocab)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    edits = 0
    total_chars = 0
    exact_top1 = 0
    exact_top5 = 0
    latencies: list[float] = []
    examples: list[dict] = []
    errors: list[dict] = []

    valid_phrases = [p for p in phrases if vocab.can_encode(p)]
    for _ in range(n_samples):
        text = rng.choice(valid_phrases)
        if mode == "horizontal" and len(text) > 7:
            text = text[:7]
        elif mode == "overlap" and len(text) > 5:
            text = text[:5]
        prof = _sample_heldout_writer(bank, rng, scramble_order=False)
        sts = composer._compose_strokes(text, mode, prof, rng, np_rng, allow_order_aug=True)
        ink = [[[(float(x)), (float(y))] for x, y in s] for s in sts]

        cands, ms = bridge.recognize(ink, top_k=5)
        latencies.append(ms)
        texts = [c["text"] for c in cands]
        pred = texts[0] if texts else ""

        d = edit_distance(pred, text)
        edits += d
        total_chars += max(1, len(text))
        if pred == text:
            exact_top1 += 1
            if len(examples) < 10:
                examples.append({"ref": text, "pred": pred, "ms": ms})
        elif len(errors) < 12:
            errors.append({"ref": text, "pred": pred, "top5": texts, "cer": round(d / len(text), 3)})
        if text in texts:
            exact_top5 += 1

    return {
        "n": n_samples,
        "cer": round(edits / max(1, total_chars), 4),
        "exact_top1": round(exact_top1 / max(1, n_samples), 4),
        "exact_top5": round(exact_top5 / max(1, n_samples), 4),
        "mean_ms": round(float(np.mean(latencies)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "sample_successes": examples,
        "sample_errors": errors,
    }


def run_evaluation(
    shw_path: Path,
    base_strokes_path: Path,
    heldout_dir: Path,
    output_json: Path | None = None,
    n_per_bucket: int = 120,
    shlm_path: Path | None = None,
) -> dict:
    vocab = load_vocab()
    bank = StrokePrototypeBank(base_strokes_path, aligned_dir=heldout_dir)
    bridge = NativeHandwriteBridge(shw_path, shlm_path=shlm_path)

    hiragana = [vocab.tokens[i] for i in vocab.categories["hiragana"]]
    katakana = [vocab.tokens[i] for i in vocab.categories["katakana"]]
    ascii_alnum = [
        vocab.tokens[i]
        for cat in ("digits", "latin_upper", "latin_lower")
        for i in vocab.categories[cat]
    ]
    common_kanji = [c for c in COMMON_KANJI_SAMPLE if c in vocab.char_to_id]
    all_kanji = [
        vocab.tokens[i]
        for cat in ("kanji_jis1", "kanji_joyo_extra", "kanji_common_extra")
        for i in vocab.categories[cat]
    ]

    report = {
        "shw_path": str(shw_path),
        "shw_size_mb": round(shw_path.stat().st_size / (1024 * 1024), 3),
        "heldout_writer_banks": bank.bank_names[1:],
        "single_unseen_writers": {
            "hiragana": _eval_single_pool(bridge, bank, hiragana, n_per_bucket, seed=101),
            "katakana": _eval_single_pool(bridge, bank, katakana, n_per_bucket, seed=102),
            "ascii_alnum": _eval_single_pool(bridge, bank, ascii_alnum, n_per_bucket, seed=103),
            "common_kanji": _eval_single_pool(bridge, bank, common_kanji, n_per_bucket, seed=104),
            "all_jis1_joyo_kanji": _eval_single_pool(bridge, bank, all_kanji, n_per_bucket * 2, seed=105),
        },
        "stroke_order_scrambled_single": {
            "common_kanji_scrambled": _eval_single_pool(
                bridge, bank, common_kanji, n_per_bucket, seed=201, scramble_order=True
            ),
            "hiragana_scrambled": _eval_single_pool(
                bridge, bank, hiragana, n_per_bucket, seed=202, scramble_order=True
            ),
        },
        "horizontal_continuous_ime": _eval_sequence_mode(
            bridge, bank, vocab, list(BUILTIN_IME_PHRASES), "horizontal", n_per_bucket, seed=301
        ),
        "overlap_continuous_words": _eval_sequence_mode(
            bridge, bank, vocab, list(OVERLAP_TEST_WORDS), "overlap", n_per_bucket, seed=401
        ),
    }
    bridge.close()

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Pretty console summary
    print(f"=== Sumire HandWrite C++17 NEON Evaluation ({report['shw_size_mb']:.2f} MB) ===")
    print(f"Held-out unseen writer fonts: {report['heldout_writer_banks']}")
    for k, v in report["single_unseen_writers"].items():
        print(f"  Single [{k:20s}]: Top-1={v['top1']*100:5.1f}%  Top-5={v['top5']*100:5.1f}%  lat={v['mean_ms']:5.1f}ms (p95={v['p95_ms']:5.1f}ms)")
    for k, v in report["stroke_order_scrambled_single"].items():
        print(f"  Scrambled [{k:17s}]: Top-1={v['top1']*100:5.1f}%  Top-5={v['top5']*100:5.1f}%  lat={v['mean_ms']:5.1f}ms")
    h = report["horizontal_continuous_ime"]
    print(f"  Horizontal Continuous IME   : CER={h['cer']*100:5.2f}%  Exact1={h['exact_top1']*100:5.1f}%  Exact5={h['exact_top5']*100:5.1f}%  lat={h['mean_ms']:5.1f}ms")
    o = report["overlap_continuous_words"]
    print(f"  Overlap Continuous Words    : CER={o['cer']*100:5.2f}%  Exact1={o['exact_top1']*100:5.1f}%  Exact5={o['exact_top5']*100:5.1f}%  lat={o['mean_ms']:5.1f}ms")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate exported SHW1 model on held-out unseen writers")
    p.add_argument("--shw", type=Path, required=True)
    p.add_argument("--shlm", type=Path, default=None)
    p.add_argument("--base-strokes", type=Path, default=Path("data/processed/base_strokes_v1.json"))
    p.add_argument("--heldout-dir", type=Path, default=Path("data/processed/eval_heldout_fonts"))
    p.add_argument("--out", type=Path, default=Path("outputs/eval_report.json"))
    p.add_argument("--n", type=int, default=120)
    args = p.parse_args()
    run_evaluation(args.shw, args.base_strokes, args.heldout_dir, args.out, n_per_bucket=args.n, shlm_path=args.shlm)
