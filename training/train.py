"""End-to-end training & 3-mode evaluation script for SumireHandwriteNet.

Runs on Mac M2 (MPS), Google Colab (CUDA with AMP bf16/fp16), or CPU.
Evaluates separately on:
  - Single character (Top-1 / Top-5 via CTC Prefix Beam Search)
  - Horizontal continuous sequences (CER)
  - Overlapping continuous sequences (CER)
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from data_pipeline.corpus_builder import TextCurriculumSampler
from data_pipeline.sequence_composer import SequenceComposer
from data_pipeline.stroke_aligner import select_device
from data_pipeline.writer_synth import StrokePrototypeBank
from training.ctc_decoder import ctc_prefix_beam_search, edit_distance, greedy_decode
from training.features import extract_features
from training.model import ModelConfig, SumireHandwriteNet
from vocab import BLANK_ID, Vocab, load_vocab


class OnlineHandwritingDataset(Dataset):
    """On-the-fly 3-mode synthetic handwriting dataset (zero massive disk cache needed)."""

    def __init__(
        self,
        composer: SequenceComposer,
        samples_per_epoch: int,
        seed: int = 42,
        fixed_mode: str | None = None,
        hard_mode: bool = False,
        allow_order_aug: bool = True,
    ) -> None:
        self.composer = composer
        self.samples_per_epoch = samples_per_epoch
        self.seed = seed
        self.fixed_mode = fixed_mode
        self.hard_mode = hard_mode
        self.allow_order_aug = allow_order_aug
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[np.ndarray, list[int], str, str]:
        item_seed = self.seed + self.epoch * 1_000_003 + idx * 97
        rng = random.Random(item_seed)
        np_rng = np.random.default_rng(item_seed)
        # Optional curriculum: during warmup epochs, emphasize single & short sequences so
        # all 3,355 character prototypes lock in rapidly before full 7-char CTC alignment.
        mode_override = self.fixed_mode
        use_hard = self.hard_mode
        warmup = getattr(self, "curriculum_warmup_epochs", 0)
        hard_ratio = getattr(self, "hard_mode_ratio", 0.0)
        if mode_override is None and warmup > 0 and self.epoch <= warmup:
            u = rng.random()
            mode_override = "single" if u < 0.60 else ("horizontal" if u < 0.85 else "overlap")
        elif not use_hard and hard_ratio > 0.0 and rng.random() < hard_ratio:
            use_hard = True

        sample = self.composer.sample(
            rng=rng,
            np_rng=np_rng,
            mode=mode_override,
            hard_mode=use_hard,
            allow_order_aug=self.allow_order_aug,
        )
        feats = extract_features(sample.strokes)
        return feats, sample.label_ids, sample.text, sample.mode


def collate_ctc_batch(batch: list[tuple[np.ndarray, list[int], str, str]]) -> dict:
    feat_list, label_list, texts, modes = zip(*batch)
    lengths = torch.tensor([f.shape[0] for f in feat_list], dtype=torch.long)
    max_t = int(lengths.max().item())
    feat_dim = feat_list[0].shape[1]

    padded = torch.zeros((len(batch), max_t, feat_dim), dtype=torch.float32)
    for i, f in enumerate(feat_list):
        padded[i, : f.shape[0]] = torch.from_numpy(f)

    targets = torch.tensor([tid for ids in label_list for tid in ids], dtype=torch.long)
    target_lengths = torch.tensor([len(ids) for ids in label_list], dtype=torch.long)
    return {
        "feats": padded,
        "lengths": lengths,
        "targets": targets,
        "target_lengths": target_lengths,
        "texts": list(texts),
        "modes": list(modes),
    }


def compute_loss(
    log_probs: torch.Tensor,
    blank_gate_logits: torch.Tensor,
    out_lengths: torch.Tensor,
    targets: torch.Tensor,
    target_lengths: torch.Tensor,
    ctc_loss_fn: nn.CTCLoss,
    blank_gate_weight: float = 0.08,
) -> tuple[torch.Tensor, float, float]:
    # CTCLoss expects [T', B, V]
    lp_t = log_probs.transpose(0, 1)
    if lp_t.device.type == "mps":
        # Apple MPS does not implement CTCLoss natively; compute loss on CPU seamlessly
        ctc_loss = ctc_loss_fn(
            lp_t.float().cpu(),
            targets.cpu(),
            out_lengths.cpu(),
            target_lengths.cpu(),
        ).to(lp_t.device)
    else:
        ctc_loss = ctc_loss_fn(
            lp_t.float(),
            targets,
            out_lengths,
            target_lengths,
        )

    # Train 1-unit Blank-Gate to predict whether frame is blank (enables Android early-skip)
    with torch.no_grad():
        is_blank = (log_probs.detach().argmax(dim=-1) == BLANK_ID).float()
        t_max = log_probs.shape[1]
        valid_mask = (torch.arange(t_max, device=log_probs.device)[None, :] < out_lengths[:, None]).float()
    bce = F.binary_cross_entropy_with_logits(blank_gate_logits.float(), is_blank, reduction="none")
    gate_loss = (bce * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)

    total = ctc_loss + blank_gate_weight * gate_loss
    return total, float(ctc_loss.item()), float(gate_loss.item())


@torch.no_grad()
def evaluate_modes(
    model: SumireHandwriteNet,
    composer: SequenceComposer,
    vocab: Vocab,
    device: torch.device,
    samples_per_mode: int = 100,
    use_beam_on_single: bool = True,
) -> dict[str, dict]:
    model.eval()
    results: dict[str, dict] = {}

    for mode in ("single", "horizontal", "overlap"):
        ds = OnlineHandwritingDataset(
            composer=composer,
            samples_per_epoch=samples_per_mode,
            seed=900_000 + hash(mode) % 10_000,
            fixed_mode=mode,
            hard_mode=False,
        )
        loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_ctc_batch)
        total_edits = 0
        total_chars = 0
        top1_hits = 0
        top5_hits = 0
        n_items = 0
        gate_skip_frames = 0
        total_frames = 0

        for batch in loader:
            feats = batch["feats"].to(device)
            lengths = batch["lengths"].to(device)
            log_probs, blank_gate, out_lengths = model(feats, lengths)
            lp_np = log_probs.cpu().numpy()
            gate_prob = torch.sigmoid(blank_gate).cpu().numpy()
            ol_np = out_lengths.cpu().numpy()

            for i, ref in enumerate(batch["texts"]):
                L = int(ol_np[i])
                frame_lp = lp_np[i, :L]
                gate_skip_frames += int((gate_prob[i, :L] > 0.995).sum())
                total_frames += L

                if mode == "single" and use_beam_on_single:
                    cands = ctc_prefix_beam_search(frame_lp, vocab, beam_width=10, top_k=5)
                    pred = cands[0].text if cands else ""
                    cand_texts = [c.text for c in cands]
                    top1_hits += int(pred == ref)
                    top5_hits += int(ref in cand_texts)
                else:
                    pred = greedy_decode(frame_lp, vocab)
                    top1_hits += int(pred == ref)

                total_edits += edit_distance(pred, ref)
                total_chars += max(1, len(ref))
                n_items += 1

        results[mode] = {
            "cer": round(total_edits / max(1, total_chars), 4),
            "exact_acc": round(top1_hits / max(1, n_items), 4),
            "top5_acc": round(top5_hits / max(1, n_items), 4) if mode == "single" else None,
            "blank_gate_skip_ratio": round(gate_skip_frames / max(1, total_frames), 4),
        }
    return results


def train(args: argparse.Namespace) -> None:
    device = select_device(args.device)
    vocab = load_vocab(args.vocab)
    bank = StrokePrototypeBank(args.base_strokes, aligned_dir=args.aligned_dir)
    corpus = TextCurriculumSampler(vocab, extra_corpus_path=args.extra_corpus)
    composer = SequenceComposer(
        bank=bank,
        vocab=vocab,
        corpus=corpus,
        mode_probs=(0.25, 0.50, 0.25),
        max_horiz_len=args.max_horiz_len,
        max_overlap_len=args.max_overlap_len,
    )

    cfg = ModelConfig(
        hidden_dim=args.hidden_dim,
        tcn_layers=args.tcn_layers,
        backbone=args.backbone,
        global_layers=args.global_layers,
        dropout=args.dropout,
        num_classes=vocab.num_classes,
    )
    model = SumireHandwriteNet(cfg).to(device)
    n_params = model.count_parameters()
    print(
        f"Model: {cfg.backbone} (hidden={cfg.hidden_dim}, params={n_params:,}, "
        f"est INT8={n_params / (1024*1024):.2f}MB) | banks={bank.num_banks} | device={device}"
    )

    train_ds = OnlineHandwritingDataset(
        composer=composer,
        samples_per_epoch=args.samples_per_epoch,
        seed=args.seed,
    )
    train_ds.curriculum_warmup_epochs = args.warmup_epochs
    train_ds.hard_mode_ratio = args.hard_ratio
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_ctc_batch,
        pin_memory=(device.type == "cuda"),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = max(1, args.epochs * len(loader))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=args.lr,
        total_steps=total_steps,
        pct_start=0.08,
        anneal_strategy="cos",
    )
    ctc_loss_fn = nn.CTCLoss(blank=BLANK_ID, zero_infinity=True)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_cer = 1e9
    start_epoch = 1

    # Colab-resilient auto-resume from latest.pt (or explicit checkpoint path)
    resume_path: Path | None = None
    if args.resume == "auto":
        cand = out_dir / "latest.pt"
        if cand.is_file():
            resume_path = cand
    elif args.resume:
        cand = Path(args.resume)
        if cand.is_file():
            resume_path = cand

    if resume_path is not None:
        ckpt_prev = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt_prev["model"])
        if "optimizer" in ckpt_prev:
            opt.load_state_dict(ckpt_prev["optimizer"])
        if "scheduler" in ckpt_prev:
            sched.load_state_dict(ckpt_prev["scheduler"])
        start_epoch = int(ckpt_prev.get("epoch", 0)) + 1
        best_cer = float(ckpt_prev.get("best_mean_cer", best_cer))
        print(f"Resumed from {resume_path} -> starting at epoch {start_epoch}/{args.epochs} (best_cer={best_cer:.4f})")

    for epoch in range(start_epoch, args.epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        t0 = time.time()
        loss_sum = 0.0
        ctc_sum = 0.0
        n_batches = 0

        for step, batch in enumerate(loader, start=1):
            feats = batch["feats"].to(device, non_blocking=True)
            lengths = batch["lengths"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                log_probs, blank_gate, out_lengths = model(feats, lengths)
                loss, ctc_val, _ = compute_loss(
                    log_probs, blank_gate, out_lengths, targets, target_lengths, ctc_loss_fn
                )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()

            sched.step()
            loss_sum += float(loss.item())
            ctc_sum += ctc_val
            n_batches += 1

            if args.log_every > 0 and step % args.log_every == 0:
                print(
                    f"  ep {epoch:02d} step {step:04d}/{len(loader)} "
                    f"loss={loss_sum/n_batches:.4f} ctc={ctc_sum/n_batches:.4f} "
                    f"lr={sched.get_last_lr()[0]:.2e}"
                )

        elapsed = time.time() - t0
        eval_stats = evaluate_modes(
            model, composer, vocab, device, samples_per_mode=args.eval_samples
        )
        mean_cer = float(np.mean([v["cer"] for v in eval_stats.values()]))
        print(
            f"[Epoch {epoch:02d}/{args.epochs}] {elapsed:.1f}s "
            f"train_ctc={ctc_sum/max(1,n_batches):.4f} | "
            f"single_top1={eval_stats['single']['exact_acc']:.3f} "
            f"top5={eval_stats['single']['top5_acc']:.3f} | "
            f"horiz_cer={eval_stats['horizontal']['cer']:.3f} | "
            f"overlap_cer={eval_stats['overlap']['cer']:.3f} | "
            f"gate_skip={eval_stats['horizontal']['blank_gate_skip_ratio']:.2f}"
        )

        slim_ckpt = {
            "epoch": epoch,
            "config": asdict(cfg),
            "vocab_version": vocab.version,
            "model": model.state_dict(),
            "eval": eval_stats,
            "best_mean_cer": min(best_cer, mean_cer),
        }
        full_ckpt = dict(slim_ckpt)
        full_ckpt["optimizer"] = opt.state_dict()
        full_ckpt["scheduler"] = sched.state_dict()
        torch.save(full_ckpt, out_dir / "latest.pt")
        if mean_cer < best_cer:
            best_cer = mean_cer
            torch.save(slim_ckpt, out_dir / "best.pt")

    (out_dir / "train_summary.json").write_text(
        json.dumps({"config": asdict(cfg), "best_mean_cer": best_cer}, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SumireHandwriteNet (3-mode CTC)")
    p.add_argument("--vocab", type=Path, default=Path("vocab/vocab_ja_v1.json"))
    p.add_argument("--base-strokes", type=Path, default=Path("data/processed/base_strokes_v1.json"))
    p.add_argument("--aligned-dir", type=Path, default=Path("data/processed/aligned_fonts"))
    p.add_argument("--extra-corpus", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("checkpoints/handwrite_v1"))
    p.add_argument("--backbone", choices=["tcn_bigru", "tcn_mhsa"], default="tcn_bigru")
    p.add_argument("--hidden-dim", type=int, default=192)
    p.add_argument("--tcn-layers", type=int, default=4)
    p.add_argument("--global-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--warmup-epochs", type=int, default=4)
    p.add_argument("--hard-ratio", type=float, default=0.25)
    p.add_argument("--resume", type=str, default="auto", help="'auto', checkpoint path, or '' to disable")
    p.add_argument("--samples-per-epoch", type=int, default=60_000)
    p.add_argument("--eval-samples", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2.5e-3)
    p.add_argument("--max-horiz-len", type=int, default=7)
    p.add_argument("--max-overlap-len", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
