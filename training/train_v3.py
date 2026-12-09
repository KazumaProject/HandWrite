"""V3 CTC + Blank-Gate Trainer for SumireVisualCRNN (Mac M2 MPS & Colab CUDA).

Supports:
  - Phase 2 fast prototype gate (`--subset proto`, ~790 chars, ~20-30 min on Colab L4)
  - Phase 2 1ch vs 3ch ablation (`--in-channels 1` vs `--in-channels 3`)
  - Phase 3 full 3,356-class training (`--subset full`)
  - Automatic checkpoint resume (`--resume auto`)
  - Real-Human Eval Bench evaluation at the end of every epoch (`--real-eval data/real_eval/samples.jsonl`)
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

from data_pipeline.dataset_v3 import SumireV3Dataset, collate_v3_batch
from training.ctc_decoder import greedy_decode as greedy_ctc_decode
from training.model_v3 import SumireVisualCRNN
from training.rasterizer import rasterize_strokes
from vocab import BLANK_ID, Vocab, load_vocab


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def select_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_real_bench(
    model: SumireVisualCRNN,
    vocab: Vocab,
    real_eval_path: Path,
    device: torch.device,
) -> dict[str, float] | None:
    """Evaluate model directly on test-only Real-Human Eval Bench (JSONL)."""
    if not real_eval_path.is_file():
        return None
    lines = [ln.strip() for ln in real_eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return None

    model.eval()
    single_ok = single_tot = 0
    multi_ed = multi_chars = 0
    for ln in lines:
        rec = json.loads(ln)
        gt = rec["label"]
        strokes = [np.asarray(st, dtype=np.float32) for st in rec["strokes"] if len(st) >= 1]
        if not strokes or not vocab.can_encode(gt):
            continue
        arr = rasterize_strokes(strokes, include_direction=(model.in_channels == 3))
        if model.in_channels == 1:
            arr = arr[:1]
        x = torch.from_numpy(arr[None]).to(device)
        lp, out_len, _ = model(x)
        pred = greedy_ctc_decode(lp[0, : int(out_len[0])].cpu().numpy(), vocab)
        if len(gt) == 1:
            single_tot += 1
            if pred == gt:
                single_ok += 1
        else:
            multi_ed += edit_distance(pred, gt)
            multi_chars += len(gt)

    res: dict[str, float] = {"real_samples": float(single_tot + (1 if multi_chars > 0 else 0))}
    if single_tot > 0:
        res["real_single_top1"] = single_ok / single_tot
    if multi_chars > 0:
        res["real_multi_cer"] = multi_ed / multi_chars
    return res


@torch.no_grad()
def evaluate_heldout(
    model: SumireVisualCRNN,
    loader: DataLoader,
    vocab: Vocab,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_edits = 0
    total_chars = 0
    exact_matches = 0
    total_samples = 0
    single_ok = 0
    single_tot = 0

    for images, widths, _, _, texts in loader:
        images = images.to(device, non_blocking=True)
        widths = widths.to(device, non_blocking=True)
        log_probs, out_lengths, _ = model(images, widths)
        lp_np = log_probs.cpu().numpy()
        lens_np = out_lengths.cpu().numpy()
        for i, gt in enumerate(texts):
            pred = greedy_ctc_decode(lp_np[i, : int(lens_np[i])], vocab)
            total_edits += edit_distance(pred, gt)
            total_chars += len(gt)
            if pred == gt:
                exact_matches += 1
            total_samples += 1
            if len(gt) == 1:
                single_tot += 1
                if pred == gt:
                    single_ok += 1

    return {
        "cer": total_edits / max(1, total_chars),
        "exact": exact_matches / max(1, total_samples),
        "single_top1": single_ok / max(1, single_tot),
        "samples": float(total_samples),
    }


def train(args: argparse.Namespace) -> None:
    device = select_device(args.device)
    vocab = load_vocab(args.vocab)
    print(f"[TrainV3] device={device} | subset={args.subset} | in_ch={args.in_channels} | hidden={args.gru_hidden}")

    train_ds = SumireV3Dataset(
        vocab=vocab,
        base_strokes_path=args.base_strokes,
        fonts_dir=args.fonts_dir,
        extra_corpus_path=args.extra_corpus,
        subset=args.subset,
        in_channels=args.in_channels,
        direction_dropout=args.dir_dropout,
        samples_per_epoch=args.samples_per_epoch,
        heldout_eval=False,
        seed=args.seed,
    )
    val_ds = SumireV3Dataset(
        vocab=vocab,
        base_strokes_path=args.base_strokes,
        fonts_dir=args.fonts_dir,
        extra_corpus_path=args.extra_corpus,
        subset=args.subset,
        in_channels=args.in_channels,
        direction_dropout=args.dir_dropout,
        samples_per_epoch=args.val_samples,
        heldout_eval=True,
        seed=args.seed + 99991,
    )
    print(
        f"[DataV3] train_fonts={len(train_ds.font_renderer.font_ids)} | "
        f"heldout_fonts={len(val_ds.font_renderer.font_ids)} | "
        f"active_chars={len(train_ds.allowed_list)}/{vocab.num_classes - 1}"
    )

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_v3_batch,
        pin_memory=pin,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(2, args.num_workers),
        collate_fn=collate_v3_batch,
        pin_memory=pin,
    )

    model = SumireVisualCRNN(
        num_classes=vocab.num_classes,
        in_channels=args.in_channels,
        gru_hidden=args.gru_hidden,
        dropout=args.dropout,
    ).to(device)
    print(
        f"[ModelV3] params={model.count_parameters():,} | "
        f"est_SHW2_INT8={model.estimate_shw2_int8_mb():.2f} MB"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(100, int(args.warmup_epochs * len(train_loader)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ctc_loss_fn = nn.CTCLoss(blank=BLANK_ID, reduction="mean", zero_infinity=True)
    use_amp = device.type == "cuda" and not args.no_amp
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = args.out_dir / "last_v3.pt"
    best_ckpt_path = args.out_dir / "best_v3.pt"
    history_path = args.out_dir / "train_history_v3.jsonl"

    start_epoch = 1
    best_cer = 1e9
    global_step = 0

    resume_path: Path | None = None
    if args.resume == "auto" and last_ckpt_path.is_file():
        resume_path = last_ckpt_path
    elif args.resume and args.resume != "auto" and Path(args.resume).is_file():
        resume_path = Path(args.resume)

    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_cer = float(ckpt.get("best_cer", 1e9))
        global_step = int(ckpt.get("global_step", 0))
        print(f"[Resume] Loaded {resume_path} -> resuming from epoch {start_epoch} (best_cer={best_cer:.4f})")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        running_loss = 0.0
        running_ctc = 0.0
        running_gate = 0.0
        n_batches = 0

        for step_idx, (images, widths, targets, target_lengths, _) in enumerate(train_loader, 1):
            images = images.to(device, non_blocking=True)
            widths = widths.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            target_lengths = target_lengths.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                log_probs, out_lengths, gate_logits = model(images, widths)

                # CTC loss (CPU fallback on Apple MPS)
                lp_tbc = log_probs.transpose(0, 1).float()
                if device.type == "mps":
                    ctc_loss = ctc_loss_fn(
                        lp_tbc.cpu(),
                        targets.cpu(),
                        out_lengths.cpu(),
                        target_lengths.cpu(),
                    ).to(device)
                else:
                    ctc_loss = ctc_loss_fn(lp_tbc, targets, out_lengths, target_lengths)

                # Blank-Gate distillation loss: match P(blank) from CTC head
                with torch.no_grad():
                    p_blank = torch.exp(log_probs[:, :, BLANK_ID].detach().float()).clamp(0.0, 1.0)
                t_max = gate_logits.shape[1]
                mask = (torch.arange(t_max, device=device)[None, :] < out_lengths[:, None]).float()
                gate_bce = F.binary_cross_entropy_with_logits(
                    gate_logits.float(), p_blank, reduction="none"
                )
                gate_loss = (gate_bce * mask).sum() / mask.sum().clamp(min=1.0)

                loss = ctc_loss + args.gate_weight * gate_loss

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
            running_loss += float(loss.item())
            running_ctc += float(ctc_loss.item())
            running_gate += float(gate_loss.item())
            n_batches += 1

            if step_idx % args.log_every == 0 or step_idx == len(train_loader):
                lr_now = scheduler.get_last_lr()[0]
                dt = time.perf_counter() - t_ep
                sps = (step_idx * args.batch_size) / max(dt, 1e-3)
                print(
                    f"  ep {epoch:02d}/{args.epochs} [{step_idx:4d}/{len(train_loader)}] "
                    f"loss={running_loss/n_batches:.4f} (ctc={running_ctc/n_batches:.4f} gate={running_gate/n_batches:.4f}) "
                    f"lr={lr_now:.2e} {sps:.0f} samp/s",
                    flush=True,
                )

        val_metrics = evaluate_heldout(model, val_loader, vocab, device)
        real_metrics = (
            evaluate_real_bench(model, vocab, args.real_eval, device)
            if args.real_eval is not None
            else None
        )
        ep_sec = time.perf_counter() - t_ep
        summary = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, n_batches), 4),
            "val_cer": round(val_metrics["cer"], 4),
            "val_exact": round(val_metrics["exact"], 4),
            "val_single_top1": round(val_metrics["single_top1"], 4),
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
                "num_classes": vocab.num_classes,
                "in_channels": args.in_channels,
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
            print(f"  -> Saved new best checkpoint ({best_ckpt_path}, val_cer={best_cer:.4f})", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SumireVisualCRNN V3")
    p.add_argument("--vocab", type=Path, default=None)
    p.add_argument("--base-strokes", type=Path, default=Path("data/processed/base_strokes_v1.json"))
    p.add_argument("--fonts-dir", type=Path, default=Path("data/fonts"))
    p.add_argument("--extra-corpus", type=Path, default=None)
    p.add_argument("--real-eval", type=Path, default=Path("data/real_eval/samples.jsonl"))
    p.add_argument("--subset", choices=("proto", "full"), default="proto")
    p.add_argument("--in-channels", type=int, choices=(1, 3), default=3)
    p.add_argument("--gru-hidden", type=int, default=160)
    p.add_argument("--dir-dropout", type=float, default=0.55)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--samples-per-epoch", type=int, default=80_000)
    p.add_argument("--val-samples", type=int, default=1_200)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2.0e-3)
    p.add_argument("--weight-decay", type=float, default=1.0e-2)
    p.add_argument("--gate-weight", type=float, default=0.15)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--resume", type=str, default="auto")
    p.add_argument("--out-dir", type=Path, default=Path("checkpoints/v3_proto_3ch"))
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
