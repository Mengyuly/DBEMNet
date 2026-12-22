#!/usr/bin/env python3
"""Seamless 50%-overlap sliding-window GeoTIFF orthomosaic inference for DBEMNet.

Implements the continuous large-scene seamless stitching protocol in Manuscript Section 3.3:
  - Sliding window: 256 x 256 pixels with 50% overlap (`stride = 128`)
  - Blending kernel: 2D separable linear triangular-window kernel eliminating tile-seam artifacts
  - Memory-safe strip streaming: reads horizontal strips from arbitrarily large GeoTIFF orthomosaics
    with top/bottom `stride` halos so cross-strip overlap blending is mathematically exact
  - Outputs a georeferenced LZW-compressed uint8 foreground probability GeoTIFF (`{prefix}_mask_prob.tif`,
    `[0, 255]` quantized from `sigmoid(mask_logits) in [0, 1]`).

Supports two spatial domain modes:
  1. Whole-orthomosaic mode (default): runs seamless inference across the entire input `--image-tif`
     (or within `--valid-mask-tif`).
  2. Tile-grid AOI mode (`--tile-grid-dir`): restricts inference to the contiguous bounding canvas
     and valid tile mask defined by `img_col_<col>_row_<row>.png` patches (with optional pixel offsets
     `--x-offset-px` / `--y-offset-px` into `--image-tif`, and `--export-tile-gt` to assemble seamless
     ground-truth mask & valid-AOI GeoTIFFs from sibling `image_label/` patches).

Example:
    python fullscene_vector_eval/infer_fullscene_seamless.py \
        --image-tif /path/to/orthomosaic.tif \
        --ckpt ./checkpoints/DBEMNET_JAPD.pth \
        --output-dir ./outputs/fullscene \
        --prefix dbemnet
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import numpy as np
import rasterio
import torch
from rasterio.transform import Affine
from rasterio.windows import Window

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models import DBEMNet, load_convnext_tiny_backbone

cv2.setNumThreads(0)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
TILE_RE = re.compile(r"^img_col_(\d+)_row_(\d+)\.png$")
BEST_RE = re.compile(r"^best_ep(?P<epoch>\d+)_dice(?P<dice>\d+(?:\.\d+)?)\.pth$")


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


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


def make_tent_weight(size: int = 256) -> np.ndarray:
    """2D separable linear triangular (tent) blending kernel for seam-free overlap fusion."""
    idx = np.arange(size, dtype=np.float32) + 0.5
    w1d = np.minimum(idx, size - idx) / (size / 2.0)
    w1d = np.clip(w1d, 1e-3, 1.0)
    return np.outer(w1d, w1d).astype(np.float32)


def sliding_positions(length: int, tile_size: int, stride: int) -> list[int]:
    """Generate 1D window start indices covering `[0, length)` completely."""
    if length <= tile_size:
        return [0]
    pos = list(range(0, length - tile_size + 1, stride))
    if pos[-1] + tile_size < length:
        pos.append(length - tile_size)
    return pos


def load_dbemnet(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    backbone = load_convnext_tiny_backbone(pretrained=False, quiet=True)
    model = DBEMNet(backbone=backbone, num_classes=2)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


def build_tile_grid(
    tile_img_dir: Path,
) -> tuple[int, int, int, int, np.ndarray, list[tuple[int, int, str]]]:
    tiles: list[tuple[int, int, str]] = []
    for p in sorted(tile_img_dir.glob("*.png")):
        m = TILE_RE.match(p.name)
        if m:
            tiles.append((int(m.group(1)), int(m.group(2)), p.name))
    if not tiles:
        raise ValueError(f"No `img_col_<c>_row_<r>.png` files found in {tile_img_dir}")

    cols = [c for c, _, _ in tiles]
    rows = [r for _, r, _ in tiles]
    c_min, c_max = min(cols), max(cols)
    r_min, r_max = min(rows), max(rows)
    valid_grid = np.zeros((r_max - r_min + 1, c_max - c_min + 1), dtype=bool)
    for c, r, _ in tiles:
        valid_grid[r - r_min, c - c_min] = True
    return c_min, c_max, r_min, r_max, valid_grid, tiles


def export_tile_gt_rasters(
    tiles: list[tuple[int, int, str]],
    c_min: int,
    r_min: int,
    canvas_h: int,
    canvas_w: int,
    tile_size: int,
    label_dir: Path,
    profile: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    gt_tif = output_dir / "gt_mask_1px.tif"
    aoi_tif = output_dir / "valid_aoi.tif"
    gt_arr = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    aoi_arr = np.zeros((canvas_h, canvas_w), dtype=np.uint8)

    for c, r, fn in tiles:
        y0 = (r - r_min) * tile_size
        x0 = (c - c_min) * tile_size
        aoi_arr[y0 : y0 + tile_size, x0 : x0 + tile_size] = 1
        lbl_path = label_dir / fn
        if not lbl_path.is_file():
            raise FileNotFoundError(f"Missing label tile: {lbl_path}")
        lbl = cv2.imread(str(lbl_path), cv2.IMREAD_GRAYSCALE)
        gt_arr[y0 : y0 + tile_size, x0 : x0 + tile_size] = (lbl >= 128).astype(np.uint8)

    with rasterio.open(gt_tif, "w", **profile) as dst:
        dst.write(gt_arr, 1)
    with rasterio.open(aoi_tif, "w", **profile) as dst:
        dst.write(aoi_arr, 1)
    print(
        f"[{now_iso()}] Exported seamless GT ({gt_tif.name}) & valid AOI ({aoi_tif.name})",
        flush=True,
    )
    return gt_tif, aoi_tif


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seamless 50%-overlap sliding-window GeoTIFF inference for DBEMNet.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--image-tif", type=Path, required=True, help="Input RGB GeoTIFF orthomosaic (>=3 bands)")
    parser.add_argument("--ckpt", type=Path, required=True, help="Trained DBEMNet .pth checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for output GeoTIFFs")
    parser.add_argument("--prefix", type=str, default="dbemnet", help="Filename prefix for output GeoTIFF")
    parser.add_argument("--tile-size", type=int, default=256, help="Sliding-window patch size in pixels")
    parser.add_argument("--stride", type=int, default=128, help="Sliding-window stride in pixels (128 = 50% overlap)")
    parser.add_argument("--strip-rows", type=int, default=4, help="Number of tile rows per streaming strip")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size for window inference")
    parser.add_argument("--valid-mask-tif", type=Path, default=None, help="Optional binary valid-AOI GeoTIFF aligned with --image-tif")
    parser.add_argument(
        "--tile-grid-dir",
        type=Path,
        default=None,
        help="Optional `test/image` directory containing `img_col_<c>_row_<r>.png` to bound AOI canvas",
    )
    parser.add_argument("--x-offset-px", type=int, default=0, help="Horizontal pixel offset of col=0 in --image-tif")
    parser.add_argument("--y-offset-px", type=int, default=0, help="Vertical pixel offset of row=0 in --image-tif")
    parser.add_argument(
        "--export-tile-gt",
        action="store_true",
        help="When --tile-grid-dir is used, also assemble seamless gt_mask_1px.tif and valid_aoi.tif from sibling image_label/",
    )
    parser.add_argument("--device", type=str, default=None, help="Device string (default: cuda:0 if available else cpu)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = resolve_checkpoint_path(args.ckpt)
    device = torch.device(args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    tile_size = args.tile_size
    stride = args.stride

    t0 = time.time()
    print(f"[{now_iso()}] Loading DBEMNet from {ckpt_path.name} on {device}", flush=True)
    model = load_dbemnet(ckpt_path=ckpt_path, device=device)

    with rasterio.open(args.image_tif) as tif_src:
        if tif_src.count < 3:
            raise ValueError(f"Expected >=3 RGB bands in {args.image_tif}, got {tif_src.count}")

        tf_src = tif_src.transform
        valid_grid: np.ndarray | None = None
        tiles_meta: list[tuple[int, int, str]] = []
        c_min = r_min = 0

        if args.tile_grid_dir is not None:
            c_min, c_max, r_min, r_max, valid_grid, tiles_meta = build_tile_grid(args.tile_grid_dir.resolve())
            n_rows, n_cols = valid_grid.shape
            canvas_h = n_rows * tile_size
            canvas_w = n_cols * tile_size
            x0_tif = c_min * tile_size + args.x_offset_px
            y0_tif = r_min * tile_size + args.y_offset_px
        else:
            canvas_h = tif_src.height
            canvas_w = tif_src.width
            n_rows = max(1, (canvas_h + tile_size - 1) // tile_size)
            n_cols = max(1, (canvas_w + tile_size - 1) // tile_size)
            x0_tif = args.x_offset_px
            y0_tif = args.y_offset_px

        canvas_tf = Affine(
            tf_src.a, tf_src.b, tf_src.c + x0_tif * tf_src.a + y0_tif * tf_src.b,
            tf_src.d, tf_src.e, tf_src.f + x0_tif * tf_src.d + y0_tif * tf_src.e,
        )

        profile: dict[str, Any] = {
            "driver": "GTiff",
            "height": canvas_h,
            "width": canvas_w,
            "count": 1,
            "dtype": "uint8",
            "crs": tif_src.crs,
            "transform": canvas_tf,
            "compress": "lzw",
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
            "nodata": 0,
        }
        if canvas_w < 256 or canvas_h < 256:
            profile["tiled"] = False
            profile.pop("blockxsize", None)
            profile.pop("blockysize", None)

        if args.export_tile_gt and args.tile_grid_dir is not None:
            lbl_dir = args.tile_grid_dir.resolve().parent / "image_label"
            export_tile_gt_rasters(
                tiles_meta, c_min, r_min, canvas_h, canvas_w, tile_size, lbl_dir, profile, output_dir
            )

        mask_tif = output_dir / f"{args.prefix}_mask_prob.tif"
        mask_tmp = output_dir / f".{args.prefix}_mask_prob.tmp.tif"

        w2d = make_tent_weight(tile_size)
        total_windows = 0

        valid_mask_src = rasterio.open(args.valid_mask_tif) if args.valid_mask_tif else None
        dst_mask = rasterio.open(mask_tmp, "w", **profile)

        try:
            strip_px_step = args.strip_rows * tile_size
            for strip_y0 in range(0, canvas_h, strip_px_step):
                strip_y1 = min(canvas_h, strip_y0 + strip_px_step)
                strip_h = strip_y1 - strip_y0

                halo_top = min(stride, strip_y0)
                halo_bot = min(stride, canvas_h - strip_y1)
                read_y0 = strip_y0 - halo_top
                read_h = strip_h + halo_top + halo_bot

                if valid_grid is not None:
                    r0 = strip_y0 // tile_size
                    r1 = (strip_y1 + tile_size - 1) // tile_size
                    tr0 = max(0, r0 - 1)
                    tr1 = min(n_rows, r1 + 1)
                    col_any = valid_grid[tr0:tr1].any(axis=0)
                    if not col_any.any():
                        zero_strip = np.zeros((strip_h, canvas_w), dtype=np.uint8)
                        dst_mask.write(zero_strip, 1, window=Window(0, strip_y0, canvas_w, strip_h))
                        continue
                    active_cols = np.flatnonzero(col_any)
                    ac0 = max(0, int(active_cols[0]) - 1)
                    ac1 = min(n_cols, int(active_cols[-1]) + 2)
                    read_x0 = ac0 * tile_size
                    read_w = (ac1 - ac0) * tile_size
                else:
                    ac0, ac1 = 0, n_cols
                    read_x0 = 0
                    read_w = canvas_w

                gx0 = x0_tif + read_x0
                gy0 = y0_tif + read_y0
                cx0 = max(0, gx0)
                cy0 = max(0, gy0)
                cx1 = min(tif_src.width, gx0 + read_w)
                cy1 = min(tif_src.height, gy0 + read_h)
                rgb = np.zeros((read_h, read_w, 3), dtype=np.uint8)
                if cx1 > cx0 and cy1 > cy0:
                    sub_rgb = np.moveaxis(
                        tif_src.read([1, 2, 3], window=Window(cx0, cy0, cx1 - cx0, cy1 - cy0)), 0, -1
                    )
                    rgb[cy0 - gy0 : cy1 - gy0, cx0 - gx0 : cx1 - gx0] = sub_rgb

                pad_h = max(0, tile_size - read_h)
                pad_w = max(0, tile_size - read_w)
                if pad_h > 0 or pad_w > 0:
                    rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
                eff_h, eff_w = rgb.shape[:2]

                acc_mask = np.zeros((eff_h, eff_w), dtype=np.float32)
                acc_w = np.zeros((eff_h, eff_w), dtype=np.float32)

                ys = sliding_positions(eff_h, tile_size, stride)
                xs = sliding_positions(eff_w, tile_size, stride)
                coords: list[tuple[int, int]] = []
                for ly in ys:
                    gy = read_y0 + ly
                    for lx in xs:
                        gx = read_x0 + lx
                        if valid_grid is not None:
                            t_r0 = max(0, gy // tile_size)
                            t_r1 = min(n_rows - 1, (gy + tile_size - 1) // tile_size)
                            t_c0 = max(0, gx // tile_size)
                            t_c1 = min(n_cols - 1, (gx + tile_size - 1) // tile_size)
                            if not valid_grid[t_r0 : t_r1 + 1, t_c0 : t_c1 + 1].any():
                                continue
                        coords.append((ly, lx))

                total_windows += len(coords)

                with torch.inference_mode():
                    for i in range(0, len(coords), args.batch_size):
                        batch_coords = coords[i : i + args.batch_size]
                        patches = np.stack(
                            [rgb[ly : ly + tile_size, lx : lx + tile_size] for ly, lx in batch_coords],
                            axis=0,
                        )
                        x = np.transpose(patches, (0, 3, 1, 2)).astype(np.float32) / 255.0
                        x = (x - IMAGENET_MEAN) / IMAGENET_STD
                        xt = torch.from_numpy(x).to(device, non_blocking=True)

                        outputs = model(xt)
                        p_mask = torch.sigmoid(outputs[0].float())[:, 0].cpu().numpy()

                        for bi, (ly, lx) in enumerate(batch_coords):
                            acc_mask[ly : ly + tile_size, lx : lx + tile_size] += p_mask[bi] * w2d
                            acc_w[ly : ly + tile_size, lx : lx + tile_size] += w2d

                core_w = acc_w[halo_top : halo_top + strip_h, :read_w]
                nz = core_w > 0
                core_mask = np.zeros((strip_h, read_w), dtype=np.float32)
                core_mask[nz] = acc_mask[halo_top : halo_top + strip_h, :read_w][nz] / core_w[nz]

                valid_sub: np.ndarray | None = None
                if valid_grid is not None:
                    r0 = strip_y0 // tile_size
                    r1 = (strip_y1 + tile_size - 1) // tile_size
                    valid_sub = np.repeat(
                        np.repeat(valid_grid[r0:r1, ac0:ac1], tile_size, axis=0), tile_size, axis=1
                    )[:strip_h, :read_w]
                elif valid_mask_src is not None:
                    vx1 = min(valid_mask_src.width, read_x0 + read_w)
                    vy1 = min(valid_mask_src.height, strip_y0 + strip_h)
                    vm = np.zeros((strip_h, read_w), dtype=np.uint8)
                    if vx1 > read_x0 and vy1 > strip_y0:
                        vm[: vy1 - strip_y0, : vx1 - read_x0] = valid_mask_src.read(
                            1, window=Window(read_x0, strip_y0, vx1 - read_x0, vy1 - strip_y0)
                        )
                    valid_sub = vm > 0

                if valid_sub is not None:
                    core_mask[~valid_sub] = 0.0

                full_mask_u8 = np.zeros((strip_h, canvas_w), dtype=np.uint8)
                full_mask_u8[:, read_x0 : read_x0 + read_w] = np.clip(np.rint(core_mask * 255.0), 0, 255).astype(np.uint8)
                dst_mask.write(full_mask_u8, 1, window=Window(0, strip_y0, canvas_w, strip_h))

                print(
                    f"[{now_iso()}] Strip y={strip_y0}..{strip_y1}/{canvas_h} completed "
                    f"(windows so far: {total_windows:,}, elapsed: {time.time() - t0:.1f}s)",
                    flush=True,
                )
        finally:
            dst_mask.close()
            if valid_mask_src:
                valid_mask_src.close()
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    os.replace(mask_tmp, mask_tif)

    elapsed = round(time.time() - t0, 2)
    manifest = {
        "architecture": "DBEMNet",
        "checkpoint_name": ckpt_path.name,
        "canvas_height_px": canvas_h,
        "canvas_width_px": canvas_w,
        "tile_size": tile_size,
        "stride": stride,
        "total_windows": total_windows,
        "elapsed_sec": elapsed,
        "outputs": {
            "mask_prob_tif": mask_tif.name,
        },
        "completed_at": now_iso(),
    }
    (output_dir / f"{args.prefix}_inference_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[{now_iso()}] Seamless inference finished ({total_windows:,} windows in {elapsed:.1f}s) -> {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
