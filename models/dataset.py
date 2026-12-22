"""Multi-task dataset loader for DBEMNet (mask + morphological boundary + signed distance).

Supports `{root}/{train,val,test}/{image,image_label}/*.png` directory layout across JAPD,
FHAPD_JS, and MAENet_UAV_Dataset_2:
  1. Topology-preserving geometric augmentation (`lossless_1px_rotation=True`): horizontal/vertical
     flips and exact 90/180/270-degree orthogonal rotations so 1-pixel shared inter-parcel boundaries
     remain intact without nearest-neighbor interpolation gaps.
  2. Explicit pure-background (`0.0`) and pure-foreground (`1.0`) handling prior to computing
     signed Euclidean distance transforms (`scipy.ndimage.distance_transform_edt`).
"""

from __future__ import annotations

import os
import random
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageEnhance
from scipy.ndimage import distance_transform_edt
from torch.utils.data import Dataset
from torchvision import transforms


class DBEMNetDataset(Dataset):
    """Multi-task agricultural parcel dataset generating mask, boundary, and signed distance targets."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        img_dir_name: str = "image",
        label_dir_name: str = "image_label",
        img_ext: str = ".png",
        mask_ext: str = ".png",
        transform: DBEMNetTransform | None = None,
        is_training: bool = False,
        lossless_1px_rotation: bool = True,
    ):
        self.root = root
        self.split = split
        self.img_dir_name = img_dir_name
        self.label_dir_name = label_dir_name
        self.img_ext = img_ext
        self.mask_ext = mask_ext
        self.transform = transform
        self.is_training = is_training
        self.lossless_1px_rotation = lossless_1px_rotation

        split_dir = os.path.join(root, split)
        img_dir = os.path.join(split_dir, img_dir_name)
        label_dir = os.path.join(split_dir, label_dir_name)

        if not os.path.exists(img_dir):
            raise FileNotFoundError(f"Image directory not found: {img_dir}")
        if not os.path.exists(label_dir):
            raise FileNotFoundError(f"Label directory not found: {label_dir}")

        img_files = sorted(f for f in os.listdir(img_dir) if f.endswith(img_ext))
        self.samples: list[dict[str, str]] = []
        for img_file in img_files:
            base_name = os.path.splitext(img_file)[0]
            mask_path = os.path.join(label_dir, base_name + mask_ext)
            if os.path.exists(mask_path):
                self.samples.append({
                    "id": base_name,
                    "image": os.path.join(img_dir, img_file),
                    "mask": mask_path,
                })

        if not self.samples:
            raise ValueError(f"No valid image-mask pairs found in {split_dir}")

        print(
            f"[DBEMNetDataset] Loaded {len(self.samples):,} samples from '{split}' "
            f"(lossless_1px_rotation={self.lossless_1px_rotation})",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _geometric_augmentation(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        if random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            image = image.transpose(Image.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.FLIP_TOP_BOTTOM)

        if self.lossless_1px_rotation:
            k = random.choice((0, 1, 2, 3))
            if k == 1:
                image = image.transpose(Image.ROTATE_90)
                mask = mask.transpose(Image.ROTATE_90)
            elif k == 2:
                image = image.transpose(Image.ROTATE_180)
                mask = mask.transpose(Image.ROTATE_180)
            elif k == 3:
                image = image.transpose(Image.ROTATE_270)
                mask = mask.transpose(Image.ROTATE_270)
        elif random.random() < 0.3:
            angle = random.uniform(-15, 15)
            image = image.rotate(angle, resample=Image.BILINEAR, expand=False)
            mask = mask.rotate(angle, resample=Image.NEAREST, expand=False)

        return image, mask

    def _color_augmentation(self, image: Image.Image) -> Image.Image:
        if random.random() < 0.6:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.2))
        if random.random() < 0.6:
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.8, 1.2))
        if random.random() < 0.5:
            image = ImageEnhance.Color(image).enhance(random.uniform(0.8, 1.2))
        if random.random() < 0.3:
            image = ImageEnhance.Sharpness(image).enhance(random.uniform(0.8, 1.2))
        return image

    def _noise_augmentation(self, image: Image.Image) -> Image.Image:
        if random.random() < 0.2:
            img_array = np.array(image).astype(np.float32)
            noise = np.random.normal(0, random.uniform(5, 15), img_array.shape)
            image = Image.fromarray(np.clip(img_array + noise, 0, 255).astype(np.uint8))
        return image

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        image = Image.open(sample["image"]).convert("RGB")
        mask = cv2.imread(sample["mask"], cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Failed to read mask file: {sample['mask']}")

        mask = (mask > 0).astype(np.uint8)
        mask_pil = Image.fromarray(mask * 255)

        if self.is_training:
            image, mask_pil = self._geometric_augmentation(image, mask_pil)
            image = self._color_augmentation(image)
            image = self._noise_augmentation(image)
            mask = (np.array(mask_pil) > 127).astype(np.uint8)

        contour = self._generate_contour(mask)
        distance = self._generate_distance(mask)

        mask_pil = Image.fromarray(mask * 255)
        contour_pil = Image.fromarray(contour * 255)
        distance_pil = Image.fromarray(np.round(distance * 255.0).clip(0, 255).astype(np.uint8))

        if self.transform is not None:
            image_t, mask_t, contour_t, distance_t = self.transform(
                image, mask_pil, contour_pil, distance_pil
            )
        else:
            image_t = transforms.ToTensor()(image)
            mask_t = (torch.from_numpy(np.array(mask_pil)).float() / 255.0).unsqueeze(0)
            contour_t = (torch.from_numpy(np.array(contour_pil)).long() // 255).long()
            distance_t = (torch.from_numpy(np.array(distance_pil)).float() / 255.0).unsqueeze(0)

        meta: dict[str, Any] = {"id": sample["id"]}
        return image_t, mask_t, contour_t, distance_t, meta

    @staticmethod
    def _generate_contour(mask: np.ndarray) -> np.ndarray:
        """3x3 morphological gradient preserving 1-pixel shared parcel seams as 3-pixel bands."""
        if mask.max() == 0 or mask.min() > 0:
            return np.zeros_like(mask, dtype=np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        return (cv2.dilate(mask, kernel, iterations=1) - cv2.erode(mask, kernel, iterations=1)).astype(np.uint8)

    @staticmethod
    def _generate_distance(mask: np.ndarray) -> np.ndarray:
        """Per-patch min-max normalized signed Euclidean distance map in [0, 1]."""
        if mask.max() == 0:
            return np.zeros_like(mask, dtype=np.float32)
        if mask.min() > 0:
            return np.ones_like(mask, dtype=np.float32)

        distance = distance_transform_edt(mask) - distance_transform_edt(1 - mask)
        d_min, d_max = float(distance.min()), float(distance.max())
        if d_max > d_min:
            distance = (distance - d_min) / (d_max - d_min)
        else:
            distance = np.zeros_like(distance)
        return distance.astype(np.float32)


class DBEMNetTransform:
    """Synchronized resize, tensor conversion, and ImageNet normalization."""

    def __init__(
        self,
        size: tuple[int, int] = (256, 256),
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ):
        self.size = size
        self.mean = list(mean)
        self.std = list(std)

    def __call__(self, image: Image.Image, mask: Image.Image, contour: Image.Image, distance: Image.Image):
        if image.size != self.size:
            image = image.resize(self.size, Image.BILINEAR)
            mask = mask.resize(self.size, Image.NEAREST)
            contour = contour.resize(self.size, Image.NEAREST)
            distance = distance.resize(self.size, Image.BILINEAR)

        image_t = transforms.Normalize(mean=self.mean, std=self.std)(transforms.ToTensor()(image))
        mask_t = (torch.from_numpy(np.array(mask)).float() / 255.0).unsqueeze(0)
        contour_t = (torch.from_numpy(np.array(contour)).long() // 255).long()
        distance_t = (torch.from_numpy(np.array(distance)).float() / 255.0).unsqueeze(0)
        return image_t, mask_t, contour_t, distance_t


def custom_collate_fn(batch):
    images = torch.stack([item[0] for item in batch])
    masks = torch.stack([item[1] for item in batch])
    contours = torch.stack([item[2] for item in batch])
    distances = torch.stack([item[3] for item in batch])
    metas = [item[4] for item in batch]
    return images, masks, contours, distances, metas


# Backward-compatible aliases
HBGNetDataset = DBEMNetDataset
HBGNetTransform = DBEMNetTransform
