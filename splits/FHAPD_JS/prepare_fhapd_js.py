#!/usr/bin/env python3
"""Reconstruct the spatially independent `FHAPD_JS` split (`2,411 / 461 / 870`) from raw FHAPD Jiangsu files.

Supports either:
  1. Official FHAPD Jiangsu directory layout: `<raw_root>/img/*.png` + `<raw_root>/mask/*.png`
     (or `<raw_root>/JS/img/*.png` + `<raw_root>/JS/mask/*.png`), OR
  2. Pre-split folders containing `{train,val,test}/{image,image_label}/*.png` (pools all tiles and
     re-assigns strictly according to `train.txt`, `val.txt`, and `test.txt`).

Usage:
    python splits/FHAPD_JS/prepare_fhapd_js.py \
        --raw-root /path/to/PNG_FHAPD/JS \
        --output-root ./data/FHAPD_JS
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def index_raw_pairs(raw_root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    images: dict[str, Path] = {}
    masks: dict[str, Path] = {}

    candidate_pairs = [
        (raw_root / "img", raw_root / "mask"),
        (raw_root / "image", raw_root / "image_label"),
        (raw_root / "images", raw_root / "labels"),
        (raw_root / "JS" / "img", raw_root / "JS" / "mask"),
    ]
    for sp in ("train", "val", "valid", "test"):
        candidate_pairs.extend([
            (raw_root / sp / "image", raw_root / sp / "image_label"),
            (raw_root / sp / "img", raw_root / sp / "mask"),
            (raw_root / sp / "images", raw_root / sp / "labels"),
        ])

    for img_dir, msk_dir in candidate_pairs:
        if img_dir.is_dir() and msk_dir.is_dir():
            for p in img_dir.glob("*.png"):
                images.setdefault(p.name, p)
            for p in msk_dir.glob("*.png"):
                masks.setdefault(p.name, p)

    if not images or not masks:
        raise FileNotFoundError(
            f"Could not locate FHAPD Jiangsu PNG image/mask directories under: {raw_root}"
        )
    return images, masks


def save_binary_mask_u8(src_mask: Path, dst_mask: Path) -> None:
    with Image.open(src_mask) as im:
        if im.mode == "L":
            arr = np.asarray(im)
            if set(np.unique(arr).tolist()).issubset({0, 255}):
                shutil.copy2(src_mask, dst_mask)
                return
            bin_u8 = (arr > 0).astype(np.uint8) * 255
        else:
            rgb = np.asarray(im.convert("RGB"))
            bin_u8 = (rgb.max(axis=-1) > 0).astype(np.uint8) * 255
    Image.fromarray(bin_u8, mode="L").save(dst_mask)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True, help="Path to raw FHAPD `JS` folder")
    parser.add_argument("--output-root", type=Path, required=True, help="Destination `FHAPD_JS` folder")
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing train.txt, val.txt, and test.txt",
    )
    args = parser.parse_args()

    images, masks = index_raw_pairs(args.raw_root.resolve())
    expected_counts = {"train": 2411, "val": 461, "test": 870}

    for split, expected in expected_counts.items():
        list_file = args.manifest_dir / f"{split}.txt"
        filenames = [line.strip() for line in list_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(filenames) != expected:
            raise ValueError(f"{list_file} has {len(filenames)} entries, expected {expected}")

        out_img_dir = args.output_root / split / "image"
        out_lbl_dir = args.output_root / split / "image_label"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        missing = [fn for fn in filenames if fn not in images or fn not in masks]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} tiles for split '{split}' (first 5: {missing[:5]})"
            )

        for fn in filenames:
            shutil.copy2(images[fn], out_img_dir / fn)
            save_binary_mask_u8(masks[fn], out_lbl_dir / fn)

        print(f"[FHAPD_JS] Prepared {split:5s}: {len(filenames):4d} image-mask pairs -> {args.output_root / split}")

    shutil.copy2(args.manifest_dir / "split_manifest.json", args.output_root / "split_manifest.json")
    print(f"[FHAPD_JS] Done. Total patches: {sum(expected_counts.values()):,} at {args.output_root.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
