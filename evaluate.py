#!/usr/bin/env python3
"""Unified evaluation script for DBEMNet across pixel-, boundary-, and object-level metrics.

Computes all 7 evaluation metrics reported in Manuscript Section 2.4 in a single FP32 pass:
  - Pixel-level (global micro-averaged): F1 (%), IoU (%), Precision, Recall, Overall Accuracy
  - Boundary-level: Boundary F1 (`Fbdy`, 5-pixel matching tolerance) and 95th-percentile Hausdorff
    distance (`HD95`, px)
  - Object-level (area-weighted, 4-connectivity primary for 1-px shared inter-parcel boundaries;
    8-connectivity also recorded in JSON): `GOC`, `GUC`, `GTC`
  - Pure-background false-positive analysis (when background-only tiles exist): `BG-FPR` (%) and
    exact-zero false-alarm tile rate (%)
  - Multi-seed aggregation: passing multiple checkpoints via `--ckpt seed1.pth seed2.pth seed3.pth`
    evaluates each checkpoint individually and reports `Mean ± SD` across seeds.

Examples:
    python evaluate.py \
        --data-root ./data/FHAPD_JS \
        --ckpt ./checkpoints/DBEMNET_FHAPD_JS.pth \
        --output-md ./outputs/fhapd_js_eval.md \
        --output-json ./outputs/fhapd_js_eval.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import (
    DBEMNet,
    DBEMNetDataset,
    DBEMNetTransform,
    custom_collate_fn,
    load_convnext_tiny_backbone,
)

cv2.setNumThreads(0)
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DEFAULT_BOUNDARY_TOL_PX: int = 5
BEST_RE = re.compile(r"^best_ep(?P<epoch>\d+)_dice(?P<dice>\d+(?:\.\d+)?)\.pth$")


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_checkpoint_path(target: Path) -> Path:
    if target.is_file():
        return target.resolve()
    ckpt_dir = target / "ckpts" if (target / "ckpts").is_dir() else target
    if ckpt_dir.is_dir():
        scored: list[tuple[float, int, Path]] = []
        for p in ckpt_dir.glob("best_ep*_dice*.pth"):
            m = BEST_RE.match(p.name)
            if m:
                scored.append((float(m.group("dice")), int(m.group("epoch")), p))
        if scored:
            return max(scored)[2].resolve()
        pths = sorted(ckpt_dir.glob("*.pth"))
        if len(pths) == 1:
            return pths[0].resolve()
    raise FileNotFoundError(f"Could not locate a .pth checkpoint at: {target}")


def object_error_sums(pred: np.ndarray, target: np.ndarray, connectivity: int = 4) -> dict[str, float | int]:
    gt_count, gt_labels = cv2.connectedComponents(target.astype(np.uint8), connectivity=connectivity)
    pred_count, pred_labels = cv2.connectedComponents(pred.astype(np.uint8), connectivity=connectivity)
    gt_areas = np.bincount(gt_labels.ravel(), minlength=gt_count)

    oc_sum = uc_sum = tc_sum = 0.0
    pred_area_sum = 0
    unmatched_pred = 0

    for pred_id in range(1, pred_count):
        pred_region = pred_labels == pred_id
        pred_area = int(pred_region.sum())
        overlap_ids, overlap_counts = np.unique(gt_labels[pred_region], return_counts=True)
        fg_mask = overlap_ids > 0
        if not fg_mask.any():
            oc, uc = 1.0, 1.0
            unmatched_pred += 1
        else:
            fg_ids = overlap_ids[fg_mask]
            fg_counts = overlap_counts[fg_mask]
            best_idx = int(np.argmax(fg_counts))
            inter = int(fg_counts[best_idx])
            gt_area = int(gt_areas[int(fg_ids[best_idx])])
            oc = 1.0 - inter / gt_area
            uc = 1.0 - inter / pred_area
        tc = math.sqrt((oc * oc + uc * uc) / 2.0)
        oc_sum += pred_area * oc
        uc_sum += pred_area * uc
        tc_sum += pred_area * tc
        pred_area_sum += pred_area

    return {
        "oc_sum": oc_sum,
        "uc_sum": uc_sum,
        "tc_sum": tc_sum,
        "pred_area_sum": pred_area_sum,
        "pred_objects": pred_count - 1,
        "gt_objects": gt_count - 1,
        "unmatched_pred": unmatched_pred,
    }


def make_accumulator() -> dict[str, Any]:
    return {
        "n_images": 0,
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "tn": 0,
        "hd95_values": [],
        "hd95_skipped": 0,
        "bdy_pred_px": 0,
        "bdy_tgt_px": 0,
        "bdy_pred_matched": 0,
        "bdy_tgt_matched": 0,
        "cc4": {"oc_sum": 0.0, "uc_sum": 0.0, "tc_sum": 0.0, "pred_area_sum": 0, "pred_objects": 0, "gt_objects": 0},
        "cc8": {"oc_sum": 0.0, "uc_sum": 0.0, "tc_sum": 0.0, "pred_area_sum": 0, "pred_objects": 0, "gt_objects": 0},
    }


def update_accumulator(
    acc: dict[str, Any],
    pred: np.ndarray,
    target: np.ndarray,
    pred_bdy: np.ndarray,
    tgt_bdy: np.ndarray,
    dt_to_tgt: np.ndarray | None,
    dt_to_pred: np.ndarray | None,
    hd95_val: float | None,
    obj4: dict[str, Any],
    obj8: dict[str, Any],
    bdy_tol_px: int = DEFAULT_BOUNDARY_TOL_PX,
) -> None:
    acc["n_images"] += 1
    acc["tp"] += int(np.logical_and(pred, target).sum())
    acc["fp"] += int(np.logical_and(pred, ~target).sum())
    acc["fn"] += int(np.logical_and(~pred, target).sum())
    acc["tn"] += int(np.logical_and(~pred, ~target).sum())

    if hd95_val is not None:
        acc["hd95_values"].append(hd95_val)
    else:
        acc["hd95_skipped"] += 1

    p_px = int(pred_bdy.sum())
    t_px = int(tgt_bdy.sum())
    acc["bdy_pred_px"] += p_px
    acc["bdy_tgt_px"] += t_px
    if dt_to_tgt is not None and p_px > 0:
        acc["bdy_pred_matched"] += int((dt_to_tgt[pred_bdy] <= bdy_tol_px).sum())
    if dt_to_pred is not None and t_px > 0:
        acc["bdy_tgt_matched"] += int((dt_to_pred[tgt_bdy] <= bdy_tol_px).sum())

    for key, obj in (("cc4", obj4), ("cc8", obj8)):
        for k in ("oc_sum", "uc_sum", "tc_sum", "pred_area_sum", "pred_objects", "gt_objects"):
            acc[key][k] += obj[k]


def finalize_accumulator(acc: dict[str, Any]) -> dict[str, Any]:
    tp, fp, fn, tn = acc["tp"], acc["fp"], acc["fn"], acc["tn"]
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    oa = (tp + tn) / max(1, tp + fp + fn + tn)

    com = (
        acc["bdy_tgt_matched"] / acc["bdy_tgt_px"]
        if acc["bdy_tgt_px"]
        else (1.0 if acc["bdy_pred_px"] == 0 else 0.0)
    )
    corr = (
        acc["bdy_pred_matched"] / acc["bdy_pred_px"]
        if acc["bdy_pred_px"]
        else (1.0 if acc["bdy_tgt_px"] == 0 else 0.0)
    )
    fbdy = 2 * com * corr / (com + corr) if (com + corr) else 0.0

    def _obj_summary(d: dict[str, Any]) -> dict[str, Any]:
        area = d["pred_area_sum"]
        return {
            "goc": d["oc_sum"] / area if area else float("nan"),
            "guc": d["uc_sum"] / area if area else float("nan"),
            "gtc": d["tc_sum"] / area if area else float("nan"),
            "pred_objects": d["pred_objects"],
            "gt_objects": d["gt_objects"],
        }

    cc4 = _obj_summary(acc["cc4"])
    cc8 = _obj_summary(acc["cc8"])
    return {
        "n_images": acc["n_images"],
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "iou": iou,
        "oa": oa,
        "fbdy": fbdy,
        "fbdy_completeness": com,
        "fbdy_correctness": corr,
        "hd95": float(np.mean(acc["hd95_values"])) if acc["hd95_values"] else float("nan"),
        "hd95_valid_images": len(acc["hd95_values"]),
        "hd95_skipped_images": acc["hd95_skipped"],
        "goc": cc4["goc"],
        "guc": cc4["guc"],
        "gtc": cc4["gtc"],
        "object_4cc": cc4,
        "object_8cc": cc8,
    }


def evaluate_checkpoint(
    ckpt_path: Path,
    loader: DataLoader,
    device: torch.device,
    max_samples: int | None = None,
) -> dict[str, Any]:
    backbone = load_convnext_tiny_backbone(pretrained=False, quiet=True)
    model = DBEMNet(backbone=backbone, num_classes=2)

    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = raw_ckpt["state_dict"] if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt else raw_ckpt
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()

    acc_all = make_accumulator()
    acc_fg = make_accumulator()
    bg_only_tiles = 0
    bg_exact_zero_tiles = 0
    bg_fp_pixels = 0
    bg_total_pixels = 0
    kernel = np.ones((3, 3), np.uint8)
    processed = 0

    with torch.inference_mode():
        for inputs, targets_mask, _, _, _ in tqdm(loader, desc=f"[Eval {ckpt_path.name}]", leave=False):
            inputs = inputs.to(device, non_blocking=True)
            outputs = model(inputs)
            probs = torch.sigmoid(outputs[0])[:, 0].cpu().numpy()
            tgts = targets_mask[:, 0].numpy() >= 0.5
            preds = probs >= 0.5

            for b in range(preds.shape[0]):
                pred = preds[b]
                target = tgts[b]
                has_tgt = bool(target.any())
                has_pred = bool(pred.any())

                if not has_tgt:
                    bg_only_tiles += 1
                    fp_px = int(pred.sum())
                    bg_fp_pixels += fp_px
                    bg_total_pixels += pred.size
                    if fp_px == 0:
                        bg_exact_zero_tiles += 1

                if not has_tgt and not has_pred:
                    acc_all["n_images"] += 1
                    acc_all["tn"] += pred.size
                    acc_all["hd95_skipped"] += 1
                else:
                    pred_u8 = pred.astype(np.uint8)
                    tgt_u8 = target.astype(np.uint8)
                    pred_bdy = (pred_u8 - cv2.erode(pred_u8, kernel)) > 0
                    tgt_bdy = (tgt_u8 - cv2.erode(tgt_u8, kernel)) > 0
                    p_has_b = bool(pred_bdy.any())
                    t_has_b = bool(tgt_bdy.any())
                    dt_to_tgt = distance_transform_edt(~tgt_bdy) if t_has_b else None
                    dt_to_pred = distance_transform_edt(~pred_bdy) if p_has_b else None

                    hd95_val = None
                    if p_has_b and t_has_b and dt_to_tgt is not None and dt_to_pred is not None:
                        dists = np.concatenate((dt_to_tgt[pred_bdy], dt_to_pred[tgt_bdy]))
                        hd95_val = float(np.percentile(dists, 95))

                    obj4 = object_error_sums(pred, target, connectivity=4)
                    obj8 = object_error_sums(pred, target, connectivity=8)

                    update_accumulator(
                        acc_all, pred, target, pred_bdy, tgt_bdy, dt_to_tgt, dt_to_pred, hd95_val, obj4, obj8
                    )
                    if has_tgt:
                        update_accumulator(
                            acc_fg, pred, target, pred_bdy, tgt_bdy, dt_to_tgt, dt_to_pred, hd95_val, obj4, obj8
                        )

                processed += 1
                if max_samples is not None and processed >= max_samples:
                    break
            if max_samples is not None and processed >= max_samples:
                break

    total_params = sum(p.numel() for p in model.parameters())
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "checkpoint_name": ckpt_path.name,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "total_params": total_params,
        "evaluated_at": now_iso(),
        "all_tiles": finalize_accumulator(acc_all),
        "farmland_only": finalize_accumulator(acc_fg),
        "background_only": {
            "n_tiles": bg_only_tiles,
            "exact_zero_tiles": bg_exact_zero_tiles,
            "exact_zero_rate": bg_exact_zero_tiles / max(1, bg_only_tiles),
            "fp_pixels": bg_fp_pixels,
            "total_pixels": bg_total_pixels,
            "fpr": bg_fp_pixels / max(1, bg_total_pixels),
        },
    }


def fmt_pct(v: float, d: int = 2) -> str:
    return "-" if (v is None or math.isnan(float(v))) else f"{float(v) * 100.0:.{d}f}"


def fmt_num(v: float, d: int = 4) -> str:
    return "-" if (v is None or math.isnan(float(v))) else f"{float(v):.{d}f}"


def aggregate_multi_seed(runs: list[dict[str, Any]], section: str = "all_tiles") -> dict[str, dict[str, float]]:
    keys = ("f1", "iou", "fbdy", "hd95", "goc", "guc", "gtc")
    summary: dict[str, dict[str, float]] = {}
    for k in keys:
        raw_vals = np.array([float(r[section][k]) for r in runs], dtype=np.float64)
        vals = raw_vals[~np.isnan(raw_vals)]
        summary[k] = {
            "mean": float(np.mean(vals)) if len(vals) > 0 else float("nan"),
            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        }
    return summary


def render_markdown(payload: dict[str, Any]) -> str:
    runs = payload["runs"]
    first = runs[0]
    n_all = int(first["all_tiles"]["n_images"])
    n_fg = int(first["farmland_only"]["n_images"])
    n_bg = int(first["background_only"]["n_tiles"])

    lines = [
        f"# DBEMNet Evaluation Report — `{payload['dataset']}` (`{payload['split']}`, Standard FP32)",
        "",
        f"- **Evaluated at**: `{payload['evaluated_at']}`",
        f"- **Architecture**: `DBEMNet` (`{first['total_params']:,}` params = `{first['total_params'] / 1e6:.3f} M`)",
        f"- **Test patches**: `{n_all:,}` total (`{n_fg:,}` foreground-containing + `{n_bg:,}` pure-background)",
        "",
        "## 1. Main Metrics (All Test Patches, 4-Connected Object Protocol)",
        "",
        "| Checkpoint | F1 (%) ↑ | IoU (%) ↑ | Fbdy (%) ↑ | HD95 (px) ↓ | GOC ↓ | GUC ↓ | GTC ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        a = r["all_tiles"]
        lines.append(
            f"| `{r['checkpoint_name']}` | {fmt_pct(a['f1'])} | {fmt_pct(a['iou'])} | {fmt_pct(a['fbdy'])} | "
            f"{fmt_num(a['hd95'], 2)} | {fmt_num(a['goc'], 4)} | {fmt_num(a['guc'], 4)} | {fmt_num(a['gtc'], 4)} |"
        )
    if "multi_seed_summary" in payload:
        ms = payload["multi_seed_summary"]["all_tiles"]
        lines.append(
            f"| **Mean ± SD ({len(runs)} runs)** | "
            f"**{ms['f1']['mean']*100:.2f} ± {ms['f1']['sd']*100:.2f}** | "
            f"**{ms['iou']['mean']*100:.2f} ± {ms['iou']['sd']*100:.2f}** | "
            f"**{ms['fbdy']['mean']*100:.2f} ± {ms['fbdy']['sd']*100:.2f}** | "
            f"**{ms['hd95']['mean']:.2f} ± {ms['hd95']['sd']:.2f}** | "
            f"**{ms['goc']['mean']:.4f} ± {ms['goc']['sd']:.4f}** | "
            f"**{ms['guc']['mean']:.4f} ± {ms['guc']['sd']:.4f}** | "
            f"**{ms['gtc']['mean']:.4f} ± {ms['gtc']['sd']:.4f}** |"
        )

    if n_bg > 0:
        lines.extend([
            "",
            f"## 2. Farmland-Only Subset (`{n_fg:,}` patches) & Pure-Background Specificity (`{n_bg:,}` patches)",
            "",
            "| Checkpoint | FG-Only F1 (%) ↑ | FG-Only IoU (%) ↑ | FG-Only Fbdy (%) ↑ | BG-FPR (%) ↓ | BG Exact-Zero Rate (%) ↑ |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for r in runs:
            f = r["farmland_only"]
            bg = r["background_only"]
            lines.append(
                f"| `{r['checkpoint_name']}` | {fmt_pct(f['f1'])} | {fmt_pct(f['iou'])} | {fmt_pct(f['fbdy'])} | "
                f"{fmt_pct(bg['fpr'], 3)} | {fmt_pct(bg['exact_zero_rate'], 2)} |"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    default_workers = min(4, max(2, os.cpu_count() or 2))
    parser = argparse.ArgumentParser(
        description="Evaluate DBEMNet checkpoints on agricultural parcel benchmarks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", type=Path, required=True, help="Dataset root containing test/ (or --split)")
    parser.add_argument(
        "--ckpt",
        type=Path,
        nargs="+",
        required=True,
        help="One or more .pth checkpoint files (or run directories containing ckpts/)",
    )
    parser.add_argument("--dataset-name", type=str, default=None, help="Dataset display name")
    parser.add_argument("--split", type=str, default="test", help="Split subdirectory to evaluate")
    parser.add_argument("--image-size", type=int, default=256, help="Evaluation patch resolution")
    parser.add_argument("--batch-size", type=int, default=16, help="Evaluation mini-batch size")
    parser.add_argument("--workers", type=int, default=default_workers, help="DataLoader workers")
    parser.add_argument("--device", type=str, default=None, help="Device string (default: cuda:0 if available else cpu)")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional sample limit for quick smoke testing")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save full JSON metrics")
    parser.add_argument("--output-md", type=Path, default=None, help="Optional path to save Markdown report")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_root = args.data_root.resolve()
    dataset_name = args.dataset_name or data_root.name
    device = torch.device(args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu"))

    ckpt_paths = [resolve_checkpoint_path(p) for p in args.ckpt]
    dataset = DBEMNetDataset(
        root=str(data_root),
        split=args.split,
        transform=DBEMNetTransform(size=(args.image_size, args.image_size)),
        is_training=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=custom_collate_fn,
    )

    runs: list[dict[str, Any]] = []
    for ckpt_path in ckpt_paths:
        print(f"[{now_iso()}] Evaluating checkpoint: {ckpt_path} on {dataset_name}/{args.split} ({device})", flush=True)
        runs.append(
            evaluate_checkpoint(
                ckpt_path=ckpt_path,
                loader=loader,
                device=device,
                max_samples=args.max_samples,
            )
        )

    payload: dict[str, Any] = {
        "dataset": dataset_name,
        "split": args.split,
        "evaluated_at": now_iso(),
        "runs": runs,
    }
    if len(runs) > 1:
        payload["multi_seed_summary"] = {
            "all_tiles": aggregate_multi_seed(runs, "all_tiles"),
            "farmland_only": aggregate_multi_seed(runs, "farmland_only"),
        }

    report_md = render_markdown(payload)
    print("\n" + report_md)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[{now_iso()}] Saved JSON results to: {args.output_json.resolve()}", flush=True)

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(report_md, encoding="utf-8")
        print(f"[{now_iso()}] Saved Markdown report to: {args.output_md.resolve()}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
