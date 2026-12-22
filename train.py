#!/usr/bin/env python3
"""Training script for DBEMNet on agricultural parcel delineation benchmarks.

Default hyperparameters match Manuscript Section 2.5:
  - Input size:    256 x 256 RGB patches (FP32)
  - Backbone:      ConvNeXt-Tiny initialized with DINOv3 LVD-1689M weights
  - Optimizer:     AdamW (`backbone_lr=1e-5`, `decoder_lr=1e-4`, `weight_decay=1e-4`)
  - Scheduler:     CosineAnnealingLR (`T_max=100`, `eta_min=1e-6`)
  - Loss:          Joint mask (0.5*BCE + Dice) + boundary (2-class NLL) + signed distance (MSE),
                   weights = [1.0, 1.0, 1.0]
  - Augmentation:  Lossless 1-px orthogonal flips & {90, 180, 270}-deg rotations + photometric jitter
  - Selection:     Best validation checkpoint selected by global micro-averaged foreground F1 (Dice)

Example:
    python train.py \
        --data-root ./data/FHAPD_JS \
        --dinov3-pretrained ./weights/dinov3-convnext-tiny-pretrain-lvd1689m \
        --output-dir ./runs/dbemnet_fhapd_js_seed42 \
        --epochs 100 \
        --batch-size 16 \
        --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from models import (
    DBEMNet,
    DBEMNetDataset,
    DBEMNetMultiTaskLoss,
    DBEMNetTransform,
    custom_collate_fn,
    load_convnext_tiny_backbone,
)

cv2.setNumThreads(0)
BEST_CKPT_RE = re.compile(r"^best_ep(?P<epoch>\d+)_dice(?P<dice>\d+(?:\.\d+)?)\.pth$")


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def torch_save_atomic(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=".ckpt_stage_", suffix=".pth")
    os.close(fd)
    local_tmp = Path(tmp_str)
    target_tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, local_tmp)
        shutil.copyfile(local_tmp, target_tmp)
        os.replace(target_tmp, path)
    finally:
        for p in (local_tmp, target_tmp):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


def prune_old_best_checkpoints(ckpt_dir: Path, keep_best_k: int) -> None:
    if keep_best_k <= 0 or not ckpt_dir.is_dir():
        return
    scored: list[tuple[float, int, Path]] = []
    for p in ckpt_dir.glob("best_ep*_dice*.pth"):
        m = BEST_CKPT_RE.match(p.name)
        if m:
            scored.append((float(m.group("dice")), int(m.group("epoch")), p))
    if len(scored) <= keep_best_k:
        return
    scored.sort(reverse=True)
    for _, _, old_path in scored[keep_best_k:]:
        try:
            old_path.unlink()
        except OSError:
            pass


def build_model(args: argparse.Namespace) -> torch.nn.Module:
    backbone = load_convnext_tiny_backbone(
        pretrained=True,
        dinov3_pretrained=args.dinov3_pretrained,
    )
    backbone.train()
    for param in backbone.parameters():
        param.requires_grad = True
    return DBEMNet(backbone=backbone, num_classes=2, drop_rate=args.drop_rate)


def parse_args() -> argparse.Namespace:
    default_workers = min(4, max(2, os.cpu_count() or 2))
    parser = argparse.ArgumentParser(
        description="Train DBEMNet for agricultural parcel delineation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", type=Path, required=True, help="Dataset root containing train/ and val/")
    parser.add_argument("--dataset-name", type=str, default=None, help="Dataset tag for logging")
    parser.add_argument("--output-dir", type=Path, default=None, help="Run output directory")
    parser.add_argument(
        "--dinov3-pretrained",
        type=str,
        default=None,
        help="Local folder with DINOv3 ConvNeXt-Tiny (config.json + model.safetensors) or HF Hub ID",
    )
    parser.add_argument("--image-size", type=int, default=256, help="Input spatial resolution")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum training epochs")
    parser.add_argument("--patience", type=int, default=0, help="Early-stopping patience (0 disables early stopping)")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size")
    parser.add_argument("--backbone-lr", type=float, default=1e-5, help="Encoder learning rate")
    parser.add_argument("--decoder-lr", type=float, default=1e-4, help="Decoder and heads learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument("--eta-min", type=float, default=1e-6, help="Minimum cosine annealing learning rate")
    parser.add_argument(
        "--loss-weights",
        type=float,
        nargs=3,
        default=(1.0, 1.0, 1.0),
        metavar=("W_MASK", "W_BDY", "W_DIST"),
        help="Task loss weights [mask, boundary, distance]",
    )
    parser.add_argument("--drop-rate", type=float, default=0.3, help="Decoder spatial Dropout2d rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--workers", type=int, default=default_workers, help="DataLoader worker processes")
    parser.add_argument("--keep-best-k", type=int, default=2, help="Number of top validation checkpoints to keep")
    parser.add_argument("--device", type=str, default=None, help="Device string (default: cuda:0 if available else cpu)")
    parser.add_argument("--resume", action="store_true", help="Resume from ckpts/latest.pth if present")
    parser.add_argument("--max-train-steps", type=int, default=None, help="Optional cap on train batches per epoch")
    parser.add_argument("--max-val-steps", type=int, default=None, help="Optional cap on val batches per epoch")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_root = args.data_root.resolve()
    dataset_name = args.dataset_name or data_root.name

    if args.output_dir is not None:
        run_dir = args.output_dir.resolve()
    else:
        run_name = f"dbemnet_{dataset_name}_ep{args.epochs}_seed{args.seed}"
        run_dir = (Path.cwd() / "runs" / run_name).resolve()

    ckpt_dir = run_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"

    seed_all(args.seed)
    device = torch.device(args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu"))

    model = build_model(args).to(device)
    backbone_params, decoder_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (backbone_params if name.startswith("backbone.") else decoder_params).append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr, "name": "backbone"},
            {"params": decoder_params, "lr": args.decoder_lr, "name": "decoder"},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.eta_min
    )
    criterion = DBEMNetMultiTaskLoss(weights=args.loss_weights)

    img_size = (args.image_size, args.image_size)
    train_dataset = DBEMNetDataset(
        root=str(data_root),
        split="train",
        transform=DBEMNetTransform(size=img_size),
        is_training=True,
        lossless_1px_rotation=True,
    )
    val_dataset = DBEMNetDataset(
        root=str(data_root),
        split="val",
        transform=DBEMNetTransform(size=img_size),
        is_training=False,
        lossless_1px_rotation=True,
    )

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        drop_last=(len(train_dataset) >= args.batch_size),
        pin_memory=(device.type == "cuda"),
        persistent_workers=(0 < args.workers <= 4),
        generator=generator,
        collate_fn=custom_collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(0 < args.workers <= 4),
        collate_fn=custom_collate_fn,
    )

    n_bb = sum(p.numel() for p in backbone_params)
    n_dec = sum(p.numel() for p in decoder_params)
    config = {
        "architecture": "DBEMNet",
        "backbone": "DINOv3 ConvNeXt-Tiny",
        "dataset_name": dataset_name,
        "image_size": args.image_size,
        "epochs": args.epochs,
        "early_stop_patience": args.patience if args.patience > 0 else None,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": str(device),
        "backbone_lr": args.backbone_lr,
        "decoder_lr": args.decoder_lr,
        "weight_decay": args.weight_decay,
        "eta_min": args.eta_min,
        "loss_weights": list(args.loss_weights),
        "lossless_1px_rotation": True,
        "val_selection_metric": "global_micro_f1",
        "precision": "fp32",
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "trainable_backbone_params": n_bb,
        "trainable_decoder_params": n_dec,
        "total_trainable_params": n_bb + n_dec,
    }
    write_json_atomic(run_dir / "config.json", config)
    print(f"[{now_iso()}] Training configuration: {json.dumps(config, ensure_ascii=False)}", flush=True)

    start_epoch = 1
    best_dice = -1.0
    best_epoch = 0
    best_ckpt_name = ""
    history: list[dict[str, Any]] = []
    latest_path = ckpt_dir / "latest.pth"

    if args.resume and latest_path.is_file():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_dice = float(ckpt.get("best_val_dice", -1.0))
        best_epoch = int(ckpt.get("best_val_dice_epoch", 0))
        best_ckpt_name = str(ckpt.get("best_checkpoint", ""))
        history = ckpt.get("history", [])
        print(
            f"[{now_iso()}] Resumed from {latest_path.name} at epoch {start_epoch} "
            f"(best val F1={best_dice:.6f} @ epoch {best_epoch})",
            flush=True,
        )

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        tr_inter = tr_pred = tr_targ = 0.0
        steps = 0

        for step, (inputs, targets_mask, targets_contour, targets_distance, _) in enumerate(
            train_loader, start=1
        ):
            inputs = inputs.to(device, non_blocking=True)
            targets_mask = targets_mask.to(device, non_blocking=True)
            targets_contour = targets_contour.to(device, non_blocking=True)
            targets_distance = targets_distance.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = criterion(
                outputs[0], outputs[1], outputs[2],
                targets_mask, targets_contour, targets_distance,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch={epoch}, step={step}: {loss.item()}")
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            steps += 1
            with torch.no_grad():
                pred_bin = torch.sigmoid(outputs[0]) >= 0.5
                tgt_bin = targets_mask >= 0.5
                tr_inter += float((pred_bin & tgt_bin).sum())
                tr_pred += float(pred_bin.sum())
                tr_targ += float(tgt_bin.sum())

            if args.max_train_steps is not None and step >= args.max_train_steps:
                break

        train_loss = total_loss / max(1, steps)
        train_dice = (2.0 * tr_inter + 1e-7) / (tr_pred + tr_targ + 1e-7)
        scheduler.step()
        current_lrs = {g.get("name", f"g{i}"): g["lr"] for i, g in enumerate(optimizer.param_groups)}

        model.eval()
        val_loss_sum = 0.0
        val_samples = 0
        v_inter = v_pred = v_targ = 0.0

        with torch.inference_mode():
            for val_step, (inputs, targets_mask, targets_contour, targets_distance, _) in enumerate(
                val_loader, start=1
            ):
                inputs = inputs.to(device, non_blocking=True)
                targets_mask = targets_mask.to(device, non_blocking=True)
                targets_contour = targets_contour.to(device, non_blocking=True)
                targets_distance = targets_distance.to(device, non_blocking=True)

                outputs = model(inputs)
                v_loss = criterion(
                    outputs[0], outputs[1], outputs[2],
                    targets_mask, targets_contour, targets_distance,
                )
                bsz = inputs.size(0)
                val_loss_sum += float(v_loss.item()) * bsz
                val_samples += bsz

                pred_bin = torch.sigmoid(outputs[0]) >= 0.5
                tgt_bin = targets_mask >= 0.5
                v_inter += float((pred_bin & tgt_bin).sum())
                v_pred += float(pred_bin.sum())
                v_targ += float(tgt_bin.sum())

                if args.max_val_steps is not None and val_step >= args.max_val_steps:
                    break

        val_loss = val_loss_sum / max(1, val_samples)
        val_dice = (2.0 * v_inter + 1e-7) / (v_pred + v_targ + 1e-7)
        elapsed = time.time() - t0

        if val_dice > best_dice:
            best_dice = val_dice
            best_epoch = epoch
            best_path = ckpt_dir / f"best_ep{epoch:03d}_dice{val_dice:.6f}.pth"
            best_ckpt_name = best_path.name
            torch_save_atomic(model.state_dict(), best_path)
            (run_dir / "best_checkpoint.txt").write_text(best_ckpt_name + "\n", encoding="utf-8")
            print(f"[{now_iso()}] [Save] New best checkpoint: {best_ckpt_name}", flush=True)
            prune_old_best_checkpoints(ckpt_dir, args.keep_best_k)

        no_improve = epoch - best_epoch
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_f1": train_dice,
            "val_loss": val_loss,
            "val_f1": val_dice,
            "best_val_f1": best_dice,
            "best_epoch": best_epoch,
            "no_improve_epochs": no_improve,
            "seconds": round(elapsed, 2),
            "lrs": current_lrs,
        }
        history.append(record)
        write_json_atomic(run_dir / "history.json", history)

        torch_save_atomic(
            {
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_val_dice": best_dice,
                "best_val_dice_epoch": best_epoch,
                "best_checkpoint": best_ckpt_name,
                "history": history,
            },
            latest_path,
        )

        line = (
            f"epoch={epoch:03d}/{args.epochs} train_loss={train_loss:.5f} train_f1={train_dice:.5f} "
            f"val_loss={val_loss:.5f} val_f1={val_dice:.5f} best={best_dice:.5f}@{best_epoch} "
            f"seconds={elapsed:.1f}"
        )
        print(f"[{now_iso()}] {line}", flush=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

        if args.patience > 0 and no_improve >= args.patience:
            write_json_atomic(
                run_dir / "summary.json",
                {
                    "status": "early_stopped",
                    "dataset": dataset_name,
                    "seed": args.seed,
                    "last_completed_epoch": epoch,
                    "best_epoch": best_epoch,
                    "best_val_f1": best_dice,
                    "best_checkpoint": best_ckpt_name,
                    "updated_at": now_iso(),
                },
            )
            print(f"[{now_iso()}] Early stopping triggered at epoch {epoch} (patience={args.patience}).", flush=True)
            return 0

    write_json_atomic(
        run_dir / "summary.json",
        {
            "status": "completed",
            "dataset": dataset_name,
            "seed": args.seed,
            "last_completed_epoch": args.epochs,
            "best_epoch": best_epoch,
            "best_val_f1": best_dice,
            "best_checkpoint": best_ckpt_name,
            "updated_at": now_iso(),
        },
    )
    print(f"[{now_iso()}] Training completed ({args.epochs} epochs). Best val F1={best_dice:.6f} @ epoch {best_epoch}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
