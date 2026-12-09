"""Phase 2 & Phase 3 Gate Evaluator for SumireVisualCRNN (V3).

Evaluates a V3 checkpoint on:
  1. Critical V2 regression stress tests (coarse 9-pt mouse 'め', 'す', 'ぬ', 'お',
     3-stroke 'き', 2-stroke 'さ', 'シ'/'ツ'/'ソ'/'ン', sloped '東京駅', enclosed '国'/'回'/'漢',
     stacked '東京').
  2. Held-out unseen SIL OFL handwriting fonts (4 fonts never seen in training).
  3. Test-only Real-Human Eval Bench (`data/real_eval/samples.jsonl`) if present.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from data_pipeline.dataset_v3 import SumireV3Dataset, perturb_freehand_char
from data_pipeline.human_variants import build_human_variants
from training.train_v3 import edit_distance
from training.unstack_v3 import V3HandwriteRecognizer
from vocab import load_vocab


def run_v2_regression_suite(rec: V3HandwriteRecognizer, base_strokes_path: Path) -> None:
    raw = json.loads(base_strokes_path.read_text(encoding="utf-8"))
    base = {
        ch: [np.asarray(st, dtype=np.float32) for st in (v["strokes"] if isinstance(v, dict) else v)]
        for ch, v in raw["chars"].items()
    }
    variants = build_human_variants()

    print("\n=== 1. V2 Failure Regression Stress Tests ===")

    # (a) Coarse 11-point mouse 'め' (the exact failure case from V2!)
    me_coarse = [
        np.array([[0.28, 0.25], [0.32, 0.56], [0.42, 0.78]], dtype=np.float32),
        np.array([[0.64, 0.22], [0.54, 0.55], [0.28, 0.74], [0.20, 0.56], [0.40, 0.36], [0.74, 0.38], [0.80, 0.64], [0.58, 0.84]], dtype=np.float32),
    ]
    cands = rec.recognize(me_coarse, top_k=5)
    print(f"  [Coarse mouse 'め'] Top-5: {[c.text for c in cands]}  (PASS={bool(cands and cands[0].text == 'め')})")

    # (b) Critical confusable kana & human variants (multiple random freehand draws each)
    rng = random.Random(2026)
    test_chars = ["め", "ぬ", "す", "お", "き", "さ", "シ", "ツ", "ソ", "ン", "国", "回", "漢", "鬱"]
    ok_all = tot_all = 0
    for ch in test_chars:
        if ch not in base:
            continue
        hits1 = hits5 = 0
        trials = 10
        for t in range(trials):
            pool = variants.get(ch, []) + [base[ch]]
            src = pool[t % len(pool)]
            sts = perturb_freehand_char(src, ch, rng, severity=1.0)
            cands = rec.recognize(sts, top_k=5)
            texts = [c.text for c in cands]
            if texts and texts[0] == ch:
                hits1 += 1
            if ch in texts:
                hits5 += 1
        ok_all += hits1
        tot_all += trials
        print(f"  [Freehand '{ch}'] Top-1={hits1:2d}/{trials}  Top-5={hits5:2d}/{trials}")
    print(f"  --> Overall Freehand Confusable+Kanji Top-1: {ok_all}/{tot_all} ({100.0*ok_all/max(1,tot_all):.1f}%)")

    # (c) Sloped multi-character horizontal ('東京駅', 'めがね', 'すし', '今日は晴れ')
    print("\n=== 2. Sloped Horizontal Multi-Char Stress Tests (slope=+0.28) ===")
    for word in ("東京駅", "めがね", "すし", "今日は晴れ", "ありがとう"):
        if not all(ch in base for ch in word):
            continue
        sts_all: list[np.ndarray] = []
        cx = 0.0
        for ch in word:
            src = variants[ch][0] if ch in variants else base[ch]
            p_sts = perturb_freehand_char(src, ch, rng, severity=0.8)
            for s in p_sts:
                q = s.copy()
                q[:, 0] += cx
                q[:, 1] += 0.28 * q[:, 0]
                sts_all.append(q)
            cx += 1.15
        cands = rec.recognize(sts_all, top_k=5)
        print(f"  [Sloped '{word}'] Top-3: {[c.text for c in cands[:3]]}")

    # (d) Stacked / overlapping 2-char ('東京', '日本') vs enclosed single kanji ('国', '回')
    print("\n=== 3. Overlapping / Stacked vs Enclosed Kanji Tests ===")
    for word in ("東京", "日本"):
        s1 = perturb_freehand_char(base[word[0]], word[0], rng, severity=0.6)
        s2 = perturb_freehand_char(base[word[1]], word[1], rng, severity=0.6)
        # Simulate realistic 650ms pause between stacked chars, AND 150ms no-pause
        times_pause = [(i * 180.0, i * 180.0 + 100.0) for i in range(len(s1))]
        t0 = len(s1) * 180.0 + 650.0
        times_pause += [(t0 + i * 180.0, t0 + i * 180.0 + 100.0) for i in range(len(s2))]
        c_pause = rec.recognize(s1 + s2, stroke_times_ms=times_pause, top_k=5)
        c_nopause = rec.recognize(s1 + s2, stroke_times_ms=None, top_k=5)
        print(f"  [Stacked '{word}' (with pause)] Top-3: {[c.text for c in c_pause[:3]]}")
        print(f"  [Stacked '{word}' (no pause)  ] Top-3: {[c.text for c in c_nopause[:3]]}")

    for enclosed in ("国", "回", "漢"):
        sts = perturb_freehand_char(base[enclosed], enclosed, rng, severity=0.7)
        cands = rec.recognize(sts, top_k=5)
        print(f"  [Enclosed '{enclosed}' (must NOT split)] Top-3: {[c.text for c in cands[:3]]}")


def run_real_eval_bench(rec: V3HandwriteRecognizer, eval_path: Path) -> None:
    if not eval_path.is_file():
        print(f"\n=== 4. Real-Human Eval Bench ({eval_path}) ===")
        print("  (No real human samples saved yet — record via Web Demo 'テスト保存')")
        return

    lines = [ln.strip() for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"\n=== 4. Real-Human Eval Bench ({len(lines)} samples from {eval_path}) ===")
    s_top1 = s_top5 = s_tot = 0
    m_ed = m_ch = m_exact = m_tot = 0
    for idx, ln in enumerate(lines, 1):
        entry = json.loads(ln)
        gt = entry["label"]
        sts = [np.asarray(st, dtype=np.float32) for st in entry["strokes"] if len(st) >= 1]
        times = entry.get("stroke_times_ms")
        times_tup = [(float(t[0]), float(t[1])) for t in times] if times and len(times) == len(sts) else None
        cands = rec.recognize(sts, stroke_times_ms=times_tup, top_k=5)
        texts = [c.text for c in cands]
        pred = texts[0] if texts else ""
        mark = "OK" if pred == gt else ("TOP5" if gt in texts else "MISS")
        print(f"  #{idx:02d} [{entry.get('mode','?'):10s}] gt='{gt}' -> top5={texts} [{mark}]")
        if len(gt) == 1:
            s_tot += 1
            if pred == gt:
                s_top1 += 1
            if gt in texts:
                s_top5 += 1
        else:
            m_tot += 1
            m_ed += edit_distance(pred, gt)
            m_ch += len(gt)
            if pred == gt:
                m_exact += 1

    if s_tot > 0:
        print(f"  --> Real Single: Top-1={s_top1}/{s_tot} ({100*s_top1/s_tot:.1f}%), Top-5={s_top5}/{s_tot} ({100*s_top5/s_tot:.1f}%)")
    if m_tot > 0:
        print(f"  --> Real Multi:  Exact-1={m_exact}/{m_tot} ({100*m_exact/m_tot:.1f}%), CER={100*m_ed/max(1,m_ch):.2f}%")


def main() -> None:
    p = argparse.ArgumentParser(description="Run V3 / V4 Gate Evaluation")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--shlm", type=Path, default=None)
    p.add_argument("--base-strokes", type=Path, default=Path("data/processed/base_strokes_v1.json"))
    p.add_argument("--real-eval", type=Path, default=Path("data/real_eval/samples.jsonl"))
    args = p.parse_args()

    import torch
    ckpt_peek = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if ckpt_peek.get("config", {}).get("arch") == "v4_dual":
        from training.infer_v4 import V4HandwriteRecognizer
        rec = V4HandwriteRecognizer(args.ckpt, shlm_path=args.shlm)
    else:
        rec = V3HandwriteRecognizer(args.ckpt)
    run_v2_regression_suite(rec, args.base_strokes)
    run_real_eval_bench(rec, args.real_eval)


if __name__ == "__main__":
    main()
