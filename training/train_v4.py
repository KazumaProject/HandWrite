"""V4 Multitask Trainer for SumireVisualDualNet (Single-Char 2D CE + Multi-Char CTC + Blank-Gate).

Supports:
  - Phase 2 prototype gate (`--subset proto`, ~790 chars, ~25 epochs on A100 ~22 min)
  - Phase 3 full 3,356-class training (`--subset full`)
  - Optional clean MIT/CC0 real handwriting blend (`--real-train-dir`)
  - Live Real-Human Eval Bench (`--real-eval data/real_eval/samples.jsonl`) every epoch!
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_pipeline.dataset_v4 import SumireV4Dataset, collate_v4_batch
from training.ctc_decoder import greedy_decode
from training.model_v4 import SumireVisualDualNet
from training.rasterizer_v4 import rasterize_strokes_v4
from training.train_v3 import edit_distance, select_device
from vocab import BLANK_ID, Vocab, load_vocab


@torch.no_grad()
def evaluate_real_bench_v4(
    model: SumireVisualDualNet,
    vocab: Vocab,
    real_eval_path: Path,
    device: torch.device,
) -> dict[str, float] | None:
    if not real_eval_path.is_file():
        return None
    lines = [ln.strip() for ln in real_eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return None

    model.eval()
    s_top1 = s_top5 = s_tot = 0
    m_ed = m_ch = 0
    for ln in lines:
        rec = json.loads(ln)
        gt = rec["label"]
        sts = [np.asarray(st, dtype=np.float32) for st in rec["strokes"] if len(st) >= 1]
        if not sts or not vocab.can_encode(gt):
            continue
        feat, is_single = rasterize_strokes_v4(sts, include_signed_dir=True)
        x = torch.from_numpy(feat[None]).to(device)
        if len(gt) == 1 and is_single:
            out = model(x, run_single_head=True, run_ctc_head=False)
            logits = out["single_logits"][0]
            logits[BLANK_ID] = -1e9
            top5_ids = torch.topk(logits, 5).indices.cpu().tolist()
            top5 = [vocab.tokens[i] for i in top5_ids]
            s_tot += 1
            if top5[0] == gt:
                s_top1 += 1
            if gt in top5:
                s_top5 += 1
        else:
            out = model(x, run_single_head=False, run_ctc_head=True)
            lp = out["log_probs"][0, : int(out["out_lengths"][0])].cpu().numpy()
            pred = greedy_decode(lp, vocab)
            if len(gt) == 1:
                s_tot += 1
                if pred == gt:
                    s_top1 += 1
                    s_top5 += 1
            else:
                m_ed += edit_distance(pred, gt)
                m_ch += len(gt)

    res: dict[str, float] = {}
    if s_tot > 0:
        res["real_s_top1"] = s_top1 / s_tot
        res["real_s_top5"] = s_top5 / s_tot
    if m_ch > 0:
        res["real_m_cer"] = m_ed / m_ch
    return res


@torch.no_grad()
def evaluate_heldout_v4(
    model: SumireVisualDualNet,
    loader: DataLoader,
    vocab: Vocab,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_edits = total_chars = exact_matches = total_samples = 0
    s2d_top1 = s2d_top5 = s_tot = 0

    for images, widths, _, _, texts, is_single in loader:
        images = images.to(device, non_blocking=True)
        widths = widths.to(device, non_blocking=True)
        out = model(images, widths, run_single_head=True, run_ctc_head=True)

        lp_np = out["log_probs"].cpu().numpy()
        lens_np = out["out_lengths"].cpu().numpy()
        s_logits = out["single_logits"].cpu()
        s_logits[:, BLANK_ID] = -1e9
        top5_ids = torch.topk(s_logits, 5, dim=-1).indices.tolist()

        for i, gt in enumerate(texts):
            if bool(is_single[i]):
                s_tot += 1
                top5 = [vocab.tokens[idx] for idx in top5_ids[i]]
                pred = top5[0]
                if pred == gt:
                    s2d_top1 += 1
                if gt in top5:
                    s2d_top5 += 1
            else:
                pred = greedy_decode(lp_np[i, : int(lens_np[i])], vocab)

            total_edits += edit_distance(pred, gt)
            total_chars += len(gt)
            if pred == gt:
                exact_matches += 1
            total_samples += 1

    return {
        "cer": total_edits / max(1, total_chars),
        "exact": exact_matches / max(1, total_samples),
        "single2d_top1": s2d_top1 / max(1, s_tot),
        "single2d_top5": s2d_top5 / max(1, s_tot),
        "samples": float(total_samples),
    }


def train(args: argparse.Namespace) -> None:
    device = select_device(args.device)
    vocab = load_vocab(args.vocab)
    print(f"[TrainV4] device={device} | subset={args.subset} | c3={args.c3} | c4={args.c4} | gru_h={args.gru_hidden}")

    train_ds = SumireV4Dataset(
        vocab=vocab,
        base_strokes_path=args.base_strokes,
        radical_groups_path=args.radical_groups,
        fonts_dir=args.fonts_dir,
        extra_corpus_path=args.extra_corpus,
        real_train_dir=args.real_train_dir,
        subset=args.subset,
        signed_dir_dropout=args.dir_dropout,
        samples_per_epoch=args.samples_per_epoch,
        heldout_eval=False,
        seed=args.seed,
    )
    val_ds = SumireV4Dataset(
        vocab=vocab,
        base_strokes_path=args.base_strokes,
        radical_groups_path=args.radical_groups,
        fonts_dir=args.fonts_dir,
        extra_corpus_path=args.extra_corpus,
        real_train_dir=None,
        subset=args.subset,
        signed_dir_dropout=args.dir_dropout,
        samples_per_epoch=args.val_samples,
        heldout_eval=True,
        seed=args.seed + 99991,
    )
    print(
        f"[DataV4] train_fonts={len(train_ds.font_renderer.font_ids)} | "
        f"heldout_fonts={len(val_ds.font_renderer.font_ids)} | "
        f"radicals={len(train_ds.radical_groups)} | real_train={len(train_ds.real_samples)} | "
        f"active_chars={len(train_ds.allowed_list)}/{vocab.num_classes - 1}"
    )

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_v4_batch,
        pin_memory=pin,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(2, args.num_workers),
        collate_fn=collate_v4_batch,
        pin_memory=pin,
    )

    model = SumireVisualDualNet(
        num_classes=vocab.num_classes,
        in_channels=7,
        c3=args.c3,
        c4=args.c4,
        gru_hidden=args.gru_hidden,
        dropout=args.dropout,
    ).to(device)
    print(
        f"[ModelV4] params={model.count_parameters():,} | "
        f"est_SHW3_INT8={model.estimate_shw3_int8_mb():.2f} MB"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(100, int(args.warmup_epochs * len(train_loader)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ctc_loss_fn = nn.CTCLoss(blank=BLANK_ID, reduction="mean", zero_infinity=True)
    ce_loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    use_amp = device.type == "cuda" and not args.no_amp
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = args.out_dir / "last_v4.pt"
    best_ckpt_path = args.out_dir / "best_v4.pt"
    history_path = args.out_dir / "train_history_v4.jsonl"

    start_epoch = 1
    best_cer = 1e9
    global_step = 0

    resume_path: Path | None = None
    if args.resume == "auto" and last_ckpt_path.is_file():
        resume_path = last_ckpt_path
    elif args.resume and args.resume != "auto" and Path(args.resume).is_file():
        resume_path = Path(args.resume)

    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_cer = float(ckpt.get("best_cer", 1e9))
        global_step = int(ckpt.get("global_step", 0))
        print(f"[Resume] Loaded {resume_path} -> epoch {start_epoch} (best_cer={best_cer:.4f})")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        sum_loss = sum_ctc = sum_ce = sum_gate = 0.0
        n_batches = 0

        for step_idx, (images, widths, targets, target_lengths, _, is_single) in enumerate(train_loader, 1):
            images = images.to(device, non_blocking=True)
            widths = widths.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            target_lengths = target_lengths.to(device, non_blocking=True)
            is_single = is_single.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(images, widths, run_single_head=True, run_ctc_head=True)
                log_probs = out["log_probs"]
                out_lengths = out["out_lengths"]
                gate_logits = out["blank_gate_logits"]
                single_logits = out["single_logits"]

                # 1. Multi-char + single-char CTC loss
                lp_tbc = log_probs.transpose(0, 1).float()
                if device.type == "mps":
                    ctc_loss = ctc_loss_fn(
                        lp_tbc.cpu(), targets.cpu(), out_lengths.cpu(), target_lengths.cpu()
                    ).to(device)
                else:
                    ctc_loss = ctc_loss_fn(lp_tbc, targets, out_lengths, target_lengths)

                # 2. Direct 2D Spatial Pyramid Cross-Entropy loss on single-char samples!
                if bool(is_single.any()):
                    # Extract single-char target IDs using cumulative target_lengths offsets
                    offsets = torch.cumsum(target_lengths, dim=0) - target_lengths
                    single_idx = torch.nonzero(is_single, as_tuple=False).squeeze(-1)
                    single_targets = targets[offsets[single_idx]]
                    ce_loss = ce_loss_fn(single_logits[single_idx].float(), single_targets)
                else:
                    ce_loss = torch.zeros((), device=device)

                # 3. Blank-Gate distillation loss
                with torch.no_grad():
                    p_blank = torch.exp(log_probs[:, :, BLANK_ID].detach().float()).clamp(0.0, 1.0)
                t_max = gate_logits.shape[1]
                mask = (torch.arange(t_max, device=device)[None, :] < out_lengths[:, None]).float()
                gate_bce = F.binary_cross_entropy_with_logits(gate_logits.float(), p_blank, reduction="none")
                gate_loss = (gate_bce * mask).sum() / mask.sum().clamp(min=1.0)

                loss = ctc_loss + args.ce_weight * ce_loss + args.gate_weight * gate_loss

            if not torch.isfinite(loss):
                continue

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            scheduler.step()
            global_step += 1
            sum_loss += float(loss.item())
            sum_ctc += float(ctc_loss.item())
            sum_ce += float(ce_loss.item())
            sum_gate += float(gate_loss.item())
            n_batches += 1

            if step_idx % args.log_every == 0 or step_idx == len(train_loader):
                lr_now = scheduler.get_last_lr()[0]
                dt = time.perf_counter() - t_ep
                sps = (step_idx * args.batch_size) / max(dt, 1e-3)
                print(
                    f"  ep {epoch:02d}/{args.epochs} [{step_idx:4d}/{len(train_loader)}] "
                    f"loss={sum_loss/n_batches:.4f} (ctc={sum_ctc/n_batches:.4f} ce2d={sum_ce/n_batches:.4f} gate={sum_gate/n_batches:.4f}) "
                    f"lr={lr_now:.2e} {sps:.0f} samp/s",
                    flush=True,
                )

        val_metrics = evaluate_heldout_v4(model, val_loader, vocab, device)
        real_metrics = evaluate_real_bench_v4(model, vocab, args.real_eval, device) if args.real_eval else None
        ep_sec = time.perf_counter() - t_ep
        summary = {
            "epoch": epoch,
            "train_loss": round(sum_loss / max(1, n_batches), 4),
            "val_cer": round(val_metrics["cer"], 4),
            "val_exact": round(val_metrics["exact"], 4),
            "val_single2d_top1": round(val_metrics["single2d_top1"], 4),
            "val_single2d_top5": round(val_metrics["single2d_top5"], 4),
            "sec": round(ep_sec, 1),
        }
        if real_metrics:
            summary.update({k: round(v, 4) for k, v in real_metrics.items()})

        print(f"[Epoch {epoch:02d}] {json.dumps(summary, ensure_ascii=False)}", flush=True)
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(summary, ensure_ascii=False) + "\n")

        ckpt_payload = {
            "epoch": epoch,
            "global_step": global_step,
            "best_cer": min(best_cer, val_metrics["cer"]),
            "config": {
                "arch": "v4_dual",
                "num_classes": vocab.num_classes,
                "in_channels": 7,
                "c3": args.c3,
                "c4": args.c4,
                "gru_hidden": args.gru_hidden,
                "subset": args.subset,
            },
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "val_metrics": val_metrics,
        }
        torch.save(ckpt_payload, last_ckpt_path)
        if val_metrics["cer"] < best_cer:
            best_cer = val_metrics["cer"]
            ckpt_payload["best_cer"] = best_cer
            torch.save(ckpt_payload, best_ckpt_path)
            print(f"  -> Saved new best V4 checkpoint ({best_ckpt_path}, val_cer={best_cer:.4f})", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SumireVisualDualNet V4")
    p.add_argument("--vocab", type=Path, default=None)
    p.add_argument("--base-strokes", type=Path, default=Path("data/processed/base_strokes_v1.json"))
    p.add_argument("--radical-groups", type=Path, default=Path("vocab/radical_groups_ja_v1.json"))
    p.add_argument("--fonts-dir", type=Path, default=Path("data/fonts"))
    p.add_argument("--extra-corpus", type=Path, default=None)
    p.add_argument("--real-train-dir", type=Path, default=None)
    p.add_argument("--real-eval", type=Path, default=Path("data/real_eval/samples.jsonl"))
    p.add_argument("--subset", choices=("proto", "full"), default="proto")
    p.add_argument("--c3", type=int, default=160)
    p.add_argument("--c4", type=int, default=224)
    p.add_argument("--gru-hidden", type=int, default=128)
    p.add_argument("--dir-dropout", type=float, default=0.60)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--warmup-epochs", type=float, default=1.5)
    p.add_argument("--samples-per-epoch", type=int, default=90_000)
    p.add_argument("--val-samples", type=int, default=1_500)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2.2e-3)
    p.add_argument("--weight-decay", type=float, default=1.0e-2)
    p.add_argument("--ce-weight", type=float, default=0.85)
    p.add_argument("--gate-weight", type=float, default=0.15)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--resume", type=str, default="auto")
    p.add_argument("--out-dir", type=Path, default=Path("checkpoints/v4_proto"))
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
