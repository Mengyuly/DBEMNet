#!/usr/bin/env python3
"""One-click quick test & 5-column multi-task visualization demo for DBEMNet.

Runs inference and quantitative evaluation on the bundled public sample patches under `demo/`
(`demo/FHAPD_JS` and/or `demo/MAENet_UAV_Dataset_2`) using zero external dependencies beyond
`requirements.txt` (pure PyTorch + OpenCV + NumPy + Pillow):
  1. Verifies offline `DINOv3ConvNextModel` construction and `strict=True` checkpoint loading.
  2. Computes all 7 core evaluation metrics (`F1`, `IoU`, `Fbdy`, `HD95`, 4-CC `GOC/GUC/GTC`) via `evaluate.py`.
  3. Saves a 5-column visual comparison grid PNG for each sample dataset:
       [RGB Input | Ground-Truth Mask | Pred Parcel Overlay (TP/FP/FN) | Pred Boundary | Pred Signed Distance]

Examples:
    python demo/run_demo.py

    python demo/run_demo.py \
        --dataset FHAPD_JS \
        --ckpt ./DBEMNET_FHAPD_JS.pth \
        --output-dir ./demo/outputs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluate import evaluate_checkpoint, render_markdown, resolve_checkpoint_path
from models import (
    DBEMNet,
    DBEMNetDataset,
    DBEMNetTransform,
    custom_collate_fn,
    load_convnext_tiny_backbone,
)

cv2.setNumThreads(0)


def auto_discover_checkpoint(dataset_name: str, search_dirs: list[Path]) -> Path | None:
    pths: list[Path] = []
    for d in search_dirs:
        if d.is_dir():
            pths.extend(sorted(d.glob("*.pth")))
    if not pths:
        return None
    key_tokens = (
        ("fhapd", "js")
        if dataset_name.lower().startswith("fhapd")
        else ("maenet", "uav")
    )
    for p in pths:
        low = p.name.lower()
        if any(tok in low for tok in key_tokens):
            return p.resolve()
    return pths[0].resolve()


def colorize_scalar_map(arr_01: np.ndarray, colormap: int) -> np.ndarray:
    u8 = np.clip(np.rint(arr_01 * 255.0), 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, colormap)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def make_mask_panel(rgb: np.ndarray, mask_bin: np.ndarray) -> np.ndarray:
    """Render binary ground-truth parcel mask with crisp green boundary contour."""
    canvas = np.zeros_like(rgb)
    canvas[mask_bin] = (235, 242, 235)
    kernel = np.ones((3, 3), np.uint8)
    u8 = mask_bin.astype(np.uint8)
    bdy = (u8 - cv2.erode(u8, kernel)) > 0
    canvas[bdy] = (0, 200, 83)
    return canvas


def make_error_overlay(rgb: np.ndarray, pred_bin: np.ndarray, gt_bin: np.ndarray) -> np.ndarray:
    """Spatial error map blended over RGB (`Green = TP`, `Red = FP`, `Blue = FN`)."""
    base = (rgb.astype(np.float32) * 0.45).astype(np.uint8)
    overlay = base.copy()
    tp = pred_bin & gt_bin
    fp = pred_bin & (~gt_bin)
    fn = (~pred_bin) & gt_bin

    overlay[tp] = (0.45 * rgb[tp] + 0.55 * np.array([46, 204, 113])).astype(np.uint8)
    overlay[fp] = (0.30 * rgb[fp] + 0.70 * np.array([231, 76, 60])).astype(np.uint8)
    overlay[fn] = (0.30 * rgb[fn] + 0.70 * np.array([52, 152, 219])).astype(np.uint8)
    return overlay


def render_five_column_grid(
    rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    title: str,
    out_png: Path,
) -> None:
    """Compose a clean 5-column multi-task figure using PIL."""
    col_headers = [
        "1. RGB Patch (256x256)",
        "2. Ground-Truth Mask",
        "3. Pred Mask (G:TP R:FP B:FN)",
        "4. Pred Boundary Map",
        "5. Pred Signed Distance",
    ]
    patch_sz = 256
    pad = 12
    left_label_w = 22
    header_h = 62
    row_title_h = 22

    n_rows = len(rows)
    n_cols = 5
    grid_w = left_label_w + pad + n_cols * (patch_sz + pad)
    grid_h = header_h + n_rows * (patch_sz + row_title_h + pad) + pad

    canvas = Image.new("RGB", (grid_w, grid_h), (250, 251, 253))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.text((left_label_w + pad, 10), title, fill=(20, 28, 36), font=font)
    for ci, cname in enumerate(col_headers):
        cx = left_label_w + pad + ci * (patch_sz + pad)
        draw.text((cx + 4, 38), cname, fill=(55, 65, 81), font=font)

    for ri, (sample_id, rgb, gt_bin, pred_bin, bdy_prob, dist_pred) in enumerate(rows):
        y_top = header_h + ri * (patch_sz + row_title_h + pad)
        inter = int(np.logical_and(pred_bin, gt_bin).sum())
        denom = int(pred_bin.sum() + gt_bin.sum())
        f1_patch = (200.0 * inter / denom) if denom > 0 else 100.0
        draw.text(
            (left_label_w + pad, y_top),
            f"Patch: {sample_id}   (Patch F1 = {f1_patch:.2f}%)",
            fill=(31, 41, 55),
            font=font,
        )
        y_img = y_top + row_title_h
        bdy_disp = np.clip(bdy_prob / max(0.15, float(np.percentile(bdy_prob, 99.8))), 0.0, 1.0)
        panels = [
            rgb,
            make_mask_panel(rgb, gt_bin),
            make_error_overlay(rgb, pred_bin, gt_bin),
            colorize_scalar_map(bdy_disp, cv2.COLORMAP_INFERNO),
            colorize_scalar_map(dist_pred, cv2.COLORMAP_VIRIDIS),
        ]
        for ci, panel in enumerate(panels):
            cx = left_label_w + pad + ci * (patch_sz + pad)
            canvas.paste(Image.fromarray(panel, mode="RGB"), (cx, y_img))
            draw.rectangle([cx - 1, y_img - 1, cx + patch_sz, y_img + patch_sz], outline=(209, 213, 219), width=1)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def run_single_dataset_demo(
    dataset_name: str,
    ckpt_path: Path,
    device: torch.device,
    output_dir: Path,
) -> None:
    data_root = DEMO_DIR / dataset_name
    if not (data_root / "test" / "image").is_dir():
        raise FileNotFoundError(f"Demo dataset folder not found: {data_root / 'test' / 'image'}")

    ds = DBEMNetDataset(
        root=str(data_root),
        split="test",
        transform=DBEMNetTransform(size=(256, 256)),
        is_training=False,
    )
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0, collate_fn=custom_collate_fn)

    eval_res = evaluate_checkpoint(
        ckpt_path=ckpt_path,
        loader=loader,
        device=device,
    )
    payload = {
        "dataset": f"{dataset_name}_demo ({len(ds)} patches)",
        "split": "test",
        "evaluated_at": eval_res["evaluated_at"],
        "runs": [eval_res],
    }
    report_md = render_markdown(payload)
    print("\n" + report_md)

    tag = dataset_name.lower()
    json_out = output_dir / f"{tag}_demo_metrics.json"
    md_out = output_dir / f"{tag}_demo_metrics.md"
    png_out = output_dir / f"{tag}_demo_visualization.png"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_out.write_text(report_md, encoding="utf-8")

    backbone = load_convnext_tiny_backbone(pretrained=False, quiet=True)
    model = DBEMNet(backbone=backbone, num_classes=2)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()

    vis_rows = []
    with torch.inference_mode():
        for inputs, targets_mask, _, _, metas in loader:
            outputs = model(inputs.to(device))
            p_mask = torch.sigmoid(outputs[0])[:, 0].cpu().numpy() >= 0.5
            p_bdy = torch.exp(outputs[1])[:, 1].cpu().numpy()
            p_dist = torch.clamp(outputs[2], 0.0, 1.0)[:, 0].cpu().numpy()
            gt_m = targets_mask[:, 0].numpy() >= 0.5

            for bi, meta in enumerate(metas):
                sid = meta["id"]
                raw_img_path = data_root / "test" / "image" / f"{sid}.png"
                rgb = np.asarray(Image.open(raw_img_path).convert("RGB").resize((256, 256), Image.BILINEAR))
                vis_rows.append((sid, rgb, gt_m[bi], p_mask[bi], p_bdy[bi], p_dist[bi]))

    a = eval_res["all_tiles"]
    title = (
        f"DBEMNet Multi-Task Demo on {dataset_name} | ckpt: {ckpt_path.name} | "
        f"Micro F1={a['f1']*100:.2f}%, IoU={a['iou']*100:.2f}%, Fbdy={a['fbdy']*100:.2f}%, GTC={a['gtc']:.4f}"
    )
    render_five_column_grid(vis_rows, title=title, out_png=png_out)
    print(f"[Demo] Saved 5-column multi-task visualization -> {png_out.resolve()}")
    print(f"[Demo] Saved quantitative Markdown & JSON      -> {md_out.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-click DBEMNet quick-test and multi-task visualization demo.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        choices=("FHAPD_JS", "MAENet_UAV_Dataset_2", "all"),
        default="auto",
        nargs="?",
        help="Demo dataset subset to run ('auto' runs every demo subset that has a matching checkpoint)",
    )
    parser.add_argument("--ckpt", type=Path, default=None, help="Optional explicit .pth checkpoint path")
    parser.add_argument("--output-dir", type=Path, default=DEMO_DIR / "outputs", help="Output directory for figures & reports")
    parser.add_argument("--device", type=str, default=None, help="Device string (default: cuda:0 if available else cpu)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    search_dirs = [REPO_ROOT, REPO_ROOT / "checkpoints"]

    if args.ckpt is not None:
        resolved = resolve_checkpoint_path(args.ckpt)
        targets = (
            ["FHAPD_JS", "MAENet_UAV_Dataset_2"]
            if args.dataset in {"all", "auto", None}
            else [args.dataset]
        )
        for ds_name in targets:
            run_single_dataset_demo(ds_name, resolved, device, args.output_dir.resolve())
        return 0

    candidate_datasets = (
        ["FHAPD_JS", "MAENet_UAV_Dataset_2"]
        if args.dataset in {"all", "auto", None}
        else [args.dataset]
    )
    ran_any = False
    all_pths: list[Path] = []
    for d in search_dirs:
        if d.is_dir():
            all_pths.extend(sorted(d.glob("*.pth")))
    if not all_pths:
        raise FileNotFoundError(
            "No .pth checkpoints found in the repository root. Download a trained DBEMNet checkpoint from "
            "GitHub Releases (v1.0) or pass `--ckpt /path/to/checkpoint.pth`."
        )

    for ds_name in candidate_datasets:
        matched = auto_discover_checkpoint(ds_name, search_dirs)
        if args.dataset in {"auto", None}:
            key_tokens = ("fhapd", "js") if ds_name == "FHAPD_JS" else ("maenet", "uav")
            if matched is not None and any(tok in matched.name.lower() for tok in key_tokens):
                run_single_dataset_demo(ds_name, matched, device, args.output_dir.resolve())
                ran_any = True
        elif matched is not None:
            run_single_dataset_demo(ds_name, matched, device, args.output_dir.resolve())
            ran_any = True

    if not ran_any:
        run_single_dataset_demo("FHAPD_JS", all_pths[0].resolve(), device, args.output_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
