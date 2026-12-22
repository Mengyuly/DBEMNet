#!/usr/bin/env python3
"""Continuous Full-Scene Seamless Pixel/Boundary & Vector-Polygon Parcel Evaluator for DBEMNet.

Implements the continuous-scene and vector-polygon parcel evaluation protocol in Manuscript Section 2.4
(Equation 30) and Section 3.3 (Table 7):
  1. Direct Binary-Mask 4-Connected Georeferenced Vectorization:
     Thresholds seamless `mask_prob.tif` at 0.5 (`mask_prob_u8 >= 128`), converts four-connected
     foreground regions directly into georeferenced vector polygons (`.gpkg`), and uniformly filters
     small isolated noise polygons (`area >= --min-area-m2`, default `50.0 m^2`).
  2. Rigorous Geometric Vector-Polygon Matching (against `--gt-vector` `.gpkg` / `.shp`):
     Computes exact planar (`m^2`) `STRtree` polygon intersections and optimal 1-to-1 Hungarian matching
     (`scipy.optimize.linear_sum_assignment`) on pairwise polygon IoU:
       - `Obj-F1@50` (%), `Obj-F1@75` (%), `mIoU@50` (%) (plus `Obj-P` and `Obj-R`)
       - `Clean 1:1` match rate (%) (unmerged, unsplit 1-to-1 matches with `IoU >= 0.50`)
       - Vector-level area-weighted `Vector GOC`, `Vector GUC`, and `Vector GTC` (Equations 23-29)
  3. Seamless Full-Scene Pixel & Boundary Metrics (optional, when `--gt-mask-tif` is given):
     Strip-wise (`24 px` EDT halo) panoramic `F1`, `IoU`, `Fbdy` (5-pixel tolerance), and
     non-agricultural `BG-FPR`.

Example:
    python fullscene_vector_eval/evaluate_fullscene_vectors.py \
        --mask-prob-tif ./outputs/fullscene/dbemnet_mask_prob.tif \
        --gt-vector /path/to/gt_test_parcels.gpkg \
        --valid-aoi-tif ./outputs/fullscene/valid_aoi.tif \
        --gt-mask-tif ./outputs/fullscene/gt_mask_1px.tif \
        --output-dir ./outputs/fullscene
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes as raster_shapes
from rasterio.transform import Affine
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment
from shapely.geometry import shape as shapely_shape
from shapely.strtree import STRtree

cv2.setNumThreads(0)
DEFAULT_BOUNDARY_TOL_PX: int = 5


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def compute_seamless_pixel_boundary_metrics(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    valid_aoi: np.ndarray,
    bdy_tol_px: int = DEFAULT_BOUNDARY_TOL_PX,
) -> dict[str, Any]:
    """Strip-wise full-scene pixel metrics + seamless Fbdy at 5-pixel tolerance (with 24-px EDT halo)."""
    h, _ = pred_bin.shape
    tp = fp = fn = tn = 0
    bdy_pred_px = 0
    bdy_tgt_px = 0
    bdy_pred_matched = 0
    bdy_tgt_matched = 0
    kernel = np.ones((3, 3), np.uint8)

    strip_h = 2048
    halo = 24
    for y0 in range(0, h, strip_h):
        y1 = min(h, y0 + strip_h)
        ry0 = max(0, y0 - halo)
        ry1 = min(h, y1 + halo)
        cy0 = y0 - ry0
        cy1 = cy0 + (y1 - y0)

        p_sub = (pred_bin[ry0:ry1] > 0) & (valid_aoi[ry0:ry1] > 0)
        g_sub = (gt_bin[ry0:ry1] > 0) & (valid_aoi[ry0:ry1] > 0)
        v_core = valid_aoi[y0:y1] > 0

        p_core = p_sub[cy0:cy1]
        g_core = g_sub[cy0:cy1]

        tp += int(np.logical_and(p_core, g_core).sum())
        fp += int(np.logical_and(p_core, ~g_core & v_core).sum())
        fn += int(np.logical_and(~p_core & v_core, g_core).sum())
        tn += int(np.logical_and(~p_core & v_core, ~g_core & v_core).sum())

        p_u8 = p_sub.astype(np.uint8)
        g_u8 = g_sub.astype(np.uint8)
        p_bdy = (p_u8 - cv2.erode(p_u8, kernel)) > 0
        g_bdy = (g_u8 - cv2.erode(g_u8, kernel)) > 0

        p_bdy_core = p_bdy[cy0:cy1]
        g_bdy_core = g_bdy[cy0:cy1]
        p_cnt = int(p_bdy_core.sum())
        g_cnt = int(g_bdy_core.sum())
        bdy_pred_px += p_cnt
        bdy_tgt_px += g_cnt

        if p_cnt > 0 and g_bdy.any():
            dt_g = distance_transform_edt(~g_bdy)[cy0:cy1]
            bdy_pred_matched += int((dt_g[p_bdy_core] <= bdy_tol_px).sum())
        if g_cnt > 0 and p_bdy.any():
            dt_p = distance_transform_edt(~p_bdy)[cy0:cy1]
            bdy_tgt_matched += int((dt_p[g_bdy_core] <= bdy_tol_px).sum())

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    bg_fpr = fp / (fp + tn) if (fp + tn) else 0.0

    com = bdy_tgt_matched / bdy_tgt_px if bdy_tgt_px else 0.0
    corr = bdy_pred_matched / bdy_pred_px if bdy_pred_px else 0.0
    fbdy = 2 * com * corr / (com + corr) if (com + corr) else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "iou": iou,
        "non_ag_bg_fpr": bg_fpr,
        "fbdy": fbdy,
        "fbdy_completeness": com,
        "fbdy_correctness": corr,
    }


def vectorize_binary_mask_4cc(
    pred_bin: np.ndarray,
    canvas_tf: Affine,
    crs: Any,
    min_area_m2: float = 1.0,
) -> gpd.GeoDataFrame:
    """Directly vectorize binary foreground mask into four-connected georeferenced parcel polygons."""
    mask_nz = pred_bin > 0
    arr = pred_bin.astype(np.uint8)
    geoms = []
    for geom_dict, _ in raster_shapes(arr, mask=mask_nz, connectivity=4, transform=canvas_tf):
        poly = shapely_shape(geom_dict)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or poly.area < min_area_m2:
            continue
        geoms.append(poly)

    return gpd.GeoDataFrame(
        {
            "pred_id": np.arange(1, len(geoms) + 1, dtype=int),
            "area_m2": [float(g.area) for g in geoms],
        },
        geometry=geoms,
        crs=crs,
    )


def evaluate_vectors_against_gt(
    pred_gdf: gpd.GeoDataFrame,
    gt_gdf: gpd.GeoDataFrame,
    min_pred_area_m2: float,
) -> dict[str, Any]:
    """Exact STRtree + Hungarian 1-to-1 geometric vector-polygon evaluation (Manuscript Section 2.4 & Table 7)."""
    pred = pred_gdf[pred_gdf["area_m2"] >= min_pred_area_m2].reset_index(drop=True)
    gt = gt_gdf.reset_index(drop=True)

    n_gt = len(gt)
    n_pred = len(pred)
    gt_geoms = list(gt.geometry)
    pred_geoms = list(pred.geometry)
    gt_areas = np.array([g.area for g in gt_geoms], dtype=np.float64)
    pred_areas = np.array([g.area for g in pred_geoms], dtype=np.float64)

    if n_gt == 0 or n_pred == 0:
        return {
            "min_pred_area_m2": min_pred_area_m2,
            "n_gt": n_gt,
            "n_pred": n_pred,
            "count_error_pct": -100.0 if n_gt > 0 else 0.0,
            "gt_area_km2": float(gt_areas.sum() / 1e6),
            "pred_area_km2": float(pred_areas.sum() / 1e6),
            "tp50": 0,
            "obj_p50": 0.0,
            "obj_r50": 0.0,
            "obj_f1_50": 0.0,
            "tp75": 0,
            "obj_p75": 0.0,
            "obj_r75": 0.0,
            "obj_f1_75": 0.0,
            "miou_matched50": 0.0,
            "clean_1to1_count": 0,
            "clean_1to1_rate_pct": 0.0,
            "vec_goc": float("nan"),
            "vec_guc": float("nan"),
            "vec_gtc": float("nan"),
        }

    gt_tree = STRtree(gt_geoms)
    pred_to_gt: list[list[tuple[int, float]]] = [[] for _ in range(n_pred)]
    gt_to_pred: list[list[tuple[int, float]]] = [[] for _ in range(n_gt)]

    for pi, pg in enumerate(pred_geoms):
        for gi_raw in gt_tree.query(pg):
            gi = int(gi_raw)
            if not pg.intersects(gt_geoms[gi]):
                continue
            ia = float(pg.intersection(gt_geoms[gi]).area)
            if ia > 0.0:
                pred_to_gt[pi].append((gi, ia))
                gt_to_pred[gi].append((pi, ia))

    # 1. Geometric area-weighted Vector GOC / GUC / GTC (Equations 23-29)
    oc_sum = uc_sum = tc_sum = 0.0
    pred_area_sum = float(pred_areas.sum())
    for pi in range(n_pred):
        pa = pred_areas[pi]
        overlaps = pred_to_gt[pi]
        if not overlaps:
            oc, uc = 1.0, 1.0
        else:
            best_gi, best_ia = max(overlaps, key=lambda x: x[1])
            oc = max(0.0, 1.0 - best_ia / gt_areas[best_gi])
            uc = max(0.0, 1.0 - best_ia / pa)
        tc = math.sqrt((oc * oc + uc * uc) / 2.0)
        oc_sum += pa * oc
        uc_sum += pa * uc
        tc_sum += pa * tc
    vec_goc = oc_sum / pred_area_sum
    vec_guc = uc_sum / pred_area_sum
    vec_gtc = tc_sum / pred_area_sum

    # 2. Optimal 1-to-1 Hungarian matching on polygon IoU matrix (Equation 30)
    active_preds = [pi for pi in range(n_pred) if pred_to_gt[pi]]
    if active_preds:
        iou_mat = np.zeros((len(active_preds), n_gt), dtype=np.float64)
        for row_i, pi in enumerate(active_preds):
            for gi, ia in pred_to_gt[pi]:
                union = pred_areas[pi] + gt_areas[gi] - ia
                iou_mat[row_i, gi] = ia / union if union > 0 else 0.0
        r_ind, c_ind = linear_sum_assignment(-iou_mat)
        matched_ious = [float(iou_mat[r, c]) for r, c in zip(r_ind, c_ind) if iou_mat[r, c] > 0.0]
        gt_best_1to1_iou = np.zeros(n_gt, dtype=np.float64)
        for r, c in zip(r_ind, c_ind):
            gt_best_1to1_iou[c] = float(iou_mat[r, c])
    else:
        matched_ious = []
        gt_best_1to1_iou = np.zeros(n_gt, dtype=np.float64)

    tp50 = sum(1 for v in matched_ious if v >= 0.50)
    tp75 = sum(1 for v in matched_ious if v >= 0.75)
    p50, r50 = tp50 / n_pred, tp50 / n_gt
    f1_50 = 2 * p50 * r50 / (p50 + r50) if (p50 + r50) else 0.0
    p75, r75 = tp75 / n_pred, tp75 / n_gt
    f1_75 = 2 * p75 * r75 / (p75 + r75) if (p75 + r75) else 0.0
    miou50 = float(np.mean([v for v in matched_ious if v >= 0.50])) if tp50 > 0 else 0.0

    # 3. Clean 1:1 Match Rate (unmerged & unsplit 1-to-1 match with IoU >= 0.50)
    merged_gt_set: set[int] = set()
    for pi in range(n_pred):
        sig_gts = [gi for gi, ia in pred_to_gt[pi] if (ia / gt_areas[gi]) >= 0.25]
        if len(sig_gts) >= 2:
            merged_gt_set.update(sig_gts)

    split_gt_set: set[int] = set()
    for gi in range(n_gt):
        sig_preds = [pi for pi, ia in gt_to_pred[gi] if (ia / gt_areas[gi]) >= 0.15]
        if len(sig_preds) >= 2:
            split_gt_set.add(gi)

    clean_1to1 = sum(
        1
        for gi in range(n_gt)
        if gt_best_1to1_iou[gi] >= 0.50 and (gi not in merged_gt_set) and (gi not in split_gt_set)
    )

    return {
        "min_pred_area_m2": min_pred_area_m2,
        "n_gt": n_gt,
        "n_pred": n_pred,
        "count_error_pct": 100.0 * (n_pred - n_gt) / n_gt,
        "gt_area_km2": float(gt_areas.sum() / 1e6),
        "pred_area_km2": float(pred_area_sum / 1e6),
        "tp50": tp50,
        "obj_p50": p50,
        "obj_r50": r50,
        "obj_f1_50": f1_50,
        "tp75": tp75,
        "obj_p75": p75,
        "obj_r75": r75,
        "obj_f1_75": f1_75,
        "miou_matched50": miou50,
        "clean_1to1_count": clean_1to1,
        "clean_1to1_rate_pct": 100.0 * clean_1to1 / n_gt,
        "vec_goc": vec_goc,
        "vec_guc": vec_guc,
        "vec_gtc": vec_gtc,
    }


def render_markdown_report(payload: dict[str, Any], min_area_m2: float) -> str:
    row = payload["result"]
    lines = [
        "# DBEMNet Continuous Full-Scene & Vector-Polygon Parcel Evaluation Report",
        "",
        f"- **Generated at**: `{payload['generated_at']}`",
        f"- **Ground sampling distance (GSD)**: `{payload['gsd_m']:.5f} m`",
        f"- **Polygon noise-filtering threshold**: `>= {min_area_m2:.1f} m^2`",
        "",
    ]

    if "vector_filtered" in row:
        v = row["vector_filtered"]
        lines.extend([
            f"## 1. Vector-Polygon Individual Parcel Evaluation (`{v['n_gt']}` Reference Polygons, Table 7 Protocol)",
            "",
            "| Method | Obj-F1@50 (%) ↑ | Obj-F1@75 (%) ↑ | mIoU@50 (%) ↑ | Clean 1:1 (%) ↑ | Vector GOC ↓ | Vector GUC ↓ | Vector GTC ↓ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            (
                f"| {row['label']} | {v['obj_f1_50']*100:.2f} | {v['obj_f1_75']*100:.2f} | "
                f"{v['miou_matched50']*100:.2f} | {v['clean_1to1_rate_pct']:.2f} | "
                f"{v['vec_goc']:.4f} | {v['vec_guc']:.4f} | {v['vec_gtc']:.4f} |"
            ),
            "",
        ])

    if "seamless_pixel_metrics" in row:
        p = row["seamless_pixel_metrics"]
        lines.extend([
            "## 2. Seamless Full-Scene Pixel & Boundary Metrics",
            "",
            "| Method | Panoramic F1 (%) ↑ | Panoramic IoU (%) ↑ | Panoramic Fbdy (%) ↑ | Non-Ag BG-FPR (%) ↓ |",
            "|---|---:|---:|---:|---:|",
            f"| {row['label']} | {p['f1']*100:.2f} | {p['iou']*100:.2f} | {p['fbdy']*100:.2f} | {p['non_ag_bg_fpr']*100:.3f} |",
            "",
        ])

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Directly vectorize seamless DBEMNet probability GeoTIFF and evaluate against reference vector parcels.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mask-prob-tif", type=Path, required=True, help="Seamless mask_prob.tif from infer_fullscene_seamless.py")
    parser.add_argument("--valid-aoi-tif", type=Path, default=None, help="Optional binary valid-AOI GeoTIFF")
    parser.add_argument("--gt-vector", type=Path, default=None, help="Optional reference parcel polygons (.gpkg / .shp) for vector evaluation")
    parser.add_argument("--gt-mask-tif", type=Path, default=None, help="Optional seamless binary GT raster for panoramic pixel/Fbdy metrics")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for output .gpkg vectors and evaluation reports")
    parser.add_argument("--prefix", type=str, default="dbemnet", help="Output filename prefix")
    parser.add_argument("--min-area-m2", type=float, default=50.0, help="Uniform minimum polygon area filter in m^2")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    vector_dir = output_dir / "vectors"
    vector_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    with rasterio.open(args.mask_prob_tif) as src:
        mask_prob = src.read(1)
        canvas_tf = src.transform
        crs = src.crs
        gsd = abs(float(canvas_tf.a))

    if args.valid_aoi_tif is not None:
        with rasterio.open(args.valid_aoi_tif) as d:
            valid_aoi = d.read(1) > 0
    else:
        valid_aoi = np.ones_like(mask_prob, dtype=bool)

    gt_bin: np.ndarray | None = None
    if args.gt_mask_tif is not None:
        with rasterio.open(args.gt_mask_tif) as d:
            gt_bin = d.read(1)

    gt_gdf: gpd.GeoDataFrame | None = None
    if args.gt_vector is not None:
        gt_gdf = gpd.read_file(args.gt_vector)
        if crs is not None and gt_gdf.crs is not None and gt_gdf.crs != crs:
            gt_gdf = gt_gdf.to_crs(crs)

    # Threshold at 0.5 (uint8 >= 128) and directly vectorize into four-connected polygons
    pred_bin = ((mask_prob >= 128) & valid_aoi).astype(np.uint8)
    gdf_all = vectorize_binary_mask_4cc(pred_bin, canvas_tf, crs, min_area_m2=1.0)
    out_gpkg = vector_dir / f"{args.prefix}_parcels_{int(args.min_area_m2)}m2.gpkg"
    gdf_all[gdf_all["area_m2"] >= args.min_area_m2].to_file(out_gpkg, driver="GPKG")
    print(f"[{now_iso()}] Saved 4-connected vector polygons -> {out_gpkg.name}", flush=True)

    entry: dict[str, Any] = {
        "key": args.prefix,
        "label": "DBEMNet",
        "vector_gpkg": f"vectors/{out_gpkg.name}",
    }
    if gt_bin is not None:
        entry["seamless_pixel_metrics"] = compute_seamless_pixel_boundary_metrics(pred_bin, gt_bin, valid_aoi)
    if gt_gdf is not None:
        entry["vector_filtered"] = evaluate_vectors_against_gt(gdf_all, gt_gdf, min_pred_area_m2=args.min_area_m2)

    payload = {
        "generated_at": now_iso(),
        "gsd_m": gsd,
        "min_area_m2": args.min_area_m2,
        "elapsed_sec": round(time.time() - t0, 2),
        "result": entry,
    }
    json_path = output_dir / f"{args.prefix}_fullscene_vector_eval.json"
    md_path = output_dir / f"{args.prefix}_fullscene_vector_eval.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report_md = render_markdown_report(payload, min_area_m2=args.min_area_m2)
    md_path.write_text(report_md, encoding="utf-8")
    print("\n" + report_md)
    print(f"[{now_iso()}] Saved full-scene evaluation JSON -> {json_path.name} and Markdown -> {md_path.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
