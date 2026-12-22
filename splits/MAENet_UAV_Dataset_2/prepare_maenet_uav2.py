#!/usr/bin/env python3
"""Reconstruct the scene-disjoint `MAENet_UAV_Dataset_2` 256x256 split (`18,536 / 4,612 / 5,908`).

Pools all 7,264 parent 512x512 tiles across the 18 UAV survey scenes from the official MAENet
Dataset 2 archive (`2classes/{train,valid,test}/{images,labels}/*.png`), assigns each parent tile to
its strictly disjoint scene split (`parent_512_{train,val,test}.txt`), converts palette/RGB farmland
masks losslessly to 8-bit binary `{0, 255}` grayscale PNGs, and crops each 512x512 tile into four
non-overlapping 256x256 quadrants (`_q00`, `_q01`, `_q10`, `_q11`) preserving the native 2.92 cm GSD.

Usage:
    python splits/MAENet_UAV_Dataset_2/prepare_maenet_uav2.py \
        --raw-root /path/to/2classes \
        --output-root ./data/MAENet_UAV_Dataset_2
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

QUADRANTS: tuple[tuple[str, slice, slice], ...] = (
    ("q00", slice(0, 256), slice(0, 256)),
    ("q01", slice(0, 256), slice(256, 512)),
    ("q10", slice(256, 512), slice(0, 256)),
    ("q11", slice(256, 512), slice(256, 512)),
)


def index_parent_512_pairs(raw_root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    images: dict[str, Path] = {}
    masks: dict[str, Path] = {}

    candidate_roots = [raw_root, raw_root / "2classes"]
    candidate_pairs: list[tuple[Path, Path]] = []
    for root in candidate_roots:
        candidate_pairs.extend([
            (root / "images", root / "labels"),
            (root / "image", root / "image_label"),
            (root / "img", root / "mask"),
        ])
        for sp in ("train", "valid", "val", "test"):
            candidate_pairs.extend([
                (root / sp / "images", root / sp / "labels"),
                (root / sp / "image", root / sp / "image_label"),
                (root / sp / "img", root / sp / "mask"),
            ])

    for img_dir, msk_dir in candidate_pairs:
        if img_dir.is_dir() and msk_dir.is_dir():
            for p in img_dir.glob("*.png"):
                images.setdefault(p.name, p)
            for p in msk_dir.glob("*.png"):
                masks.setdefault(p.name, p)

    if not images or not masks:
        raise FileNotFoundError(
            f"Could not locate official 512x512 MAENet Dataset 2 PNG directories under: {raw_root}"
        )
    return images, masks


def load_binary_mask_512(mask_path: Path) -> np.ndarray:
    with Image.open(mask_path) as im:
        if im.mode == "L":
            arr = np.asarray(im)
            bin_u8 = (arr > 0).astype(np.uint8) * 255
        else:
            # Official `2classes` palette PNG uses RGB (0, 255, 0) for farmland and (0, 0, 0) for background
            rgb = np.asarray(im.convert("RGB"))
            bin_u8 = (rgb.max(axis=-1) > 0).astype(np.uint8) * 255
    if bin_u8.shape != (512, 512):
        raise ValueError(f"Expected 512x512 parent mask at {mask_path}, got {bin_u8.shape}")
    return bin_u8


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True, help="Path to official `2classes` 512x512 dataset")
    parser.add_argument("--output-root", type=Path, required=True, help="Destination `MAENet_UAV_Dataset_2` folder")
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing parent_512_{train,val,test}.txt and {train,val,test}.txt",
    )
    args = parser.parse_args()

    images, masks = index_parent_512_pairs(args.raw_root.resolve())
    expected_parents = {"train": 4634, "val": 1153, "test": 1477}
    expected_children = {"train": 18536, "val": 4612, "test": 5908}

    for split, n_parents in expected_parents.items():
        parent_list_file = args.manifest_dir / f"parent_512_{split}.txt"
        child_list_file = args.manifest_dir / f"{split}.txt"
        parents = [line.strip() for line in parent_list_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        expected_child_set = {
            line.strip() for line in child_list_file.read_text(encoding="utf-8").splitlines() if line.strip()
        }
        if len(parents) != n_parents:
            raise ValueError(f"{parent_list_file} has {len(parents)} entries, expected {n_parents}")

        missing = [fn for fn in parents if fn not in images or fn not in masks]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} parent 512x512 tiles for '{split}' (first 5: {missing[:5]})"
            )

        out_img_dir = args.output_root / split / "image"
        out_lbl_dir = args.output_root / split / "image_label"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        written_children: list[str] = []
        for fn in parents:
            stem = Path(fn).stem
            with Image.open(images[fn]) as im_rgb:
                img_arr = np.asarray(im_rgb.convert("RGB"))
            if img_arr.shape != (512, 512, 3):
                raise ValueError(f"Expected 512x512x3 RGB image at {images[fn]}, got {img_arr.shape}")
            msk_arr = load_binary_mask_512(masks[fn])

            for qtag, ys, xs in QUADRANTS:
                child_name = f"{stem}_{qtag}.png"
                Image.fromarray(img_arr[ys, xs], mode="RGB").save(out_img_dir / child_name)
                Image.fromarray(msk_arr[ys, xs], mode="L").save(out_lbl_dir / child_name)
                written_children.append(child_name)

        if len(written_children) != expected_children[split] or set(written_children) != expected_child_set:
            raise RuntimeError(f"Child list verification failed for split '{split}'")

        print(
            f"[MAENet_UAV_Dataset_2] Prepared {split:5s}: {len(parents):4d} parents -> "
            f"{len(written_children):5d} 256x256 patches -> {args.output_root / split}"
        )

    shutil.copy2(args.manifest_dir / "split_manifest.json", args.output_root / "split_manifest.json")
    print(
        f"[MAENet_UAV_Dataset_2] Done. Total 256x256 patches: {sum(expected_children.values()):,} "
        f"at {args.output_root.resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
