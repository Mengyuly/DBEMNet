# DBEMNet: A DINOv3-Based Boundary-Enhanced Multitask Network for Agricultural Parcel Delineation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25533995.svg)](https://doi.org/10.5281/zenodo.25533995)
[![Release](https://img.shields.io/badge/Release-v1.0%20(Checkpoints)-blue)](https://github.com/Mengyuly/DBEMNet/releases/tag/v1.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official PyTorch implementation, trained model checkpoints, evaluation scripts, and spatially independent dataset split manifests for **DBEMNet** (manuscript submitted to MDPI *Agriculture*).

---

## 1. Overview

**DBEMNet** integrates a hierarchical **DINOv3 ConvNeXt-Tiny** foundation encoder (`27.820 M` parameters, pretrained on LVD-1689M) with a lightweight boundary-enhanced multi-task decoder (`3.695 M` parameters; **`31.515 M` total trainable parameters**, `17.321 G FLOPs` at $256 \times 256$ input):

- **Feature Edge Extraction Module (FEEM)**: Preserves full-resolution multi-channel boundary details via a stride-1 convolutional stem integrated with shallow ($1/4$) encoder context through CBAM and depthwise separable convolutions.
- **Boundary-Guided Fusion Module (BGFM)**: Injects dual spatial- and channel-gated boundary context into the progressive regional decoder at $1/4$ resolution via an unconstrained learnable residual scalar $\alpha$.
- **Joint Multi-Task Supervision**: Simultaneously optimizes parcel-mask segmentation (`0.5 * BCE + Dice`), morphological boundary classification (`2-class NLL`), and min-max normalized signed Euclidean distance regression (`MSE`).

---

## 2. Repository Structure

```text
.
├── train.py                                   # DBEMNet training script
├── evaluate.py                                # Unified FP32 evaluation script (7 core metrics, BG-FPR, multi-seed Mean±SD)
├── requirements.txt                           # Python package dependencies
├── LICENSE                                    # MIT License
├── CITATION.cff                               # Citation metadata for GitHub & Zenodo DOI archiving
├── configs/
│   └── dinov3-convnext-tiny/
│       └── config.json                        # ConvNeXt-Tiny architecture config for offline checkpoint loading
├── demo/                                      # Out-of-the-box sample patches & 5-column visual demo (<1 MB)
│   ├── README.md
│   ├── run_demo.py                            # One-click evaluation & multi-task visualization script
│   ├── FHAPD_JS/test/                         # 4 representative GaoFen-2 1.0 m test patches + masks
│   └── MAENet_UAV_Dataset_2/test/             # 4 representative UAV 2.92 cm test patches + masks
├── fullscene_vector_eval/                     # Continuous large-scene seamless stitching & vector-polygon evaluation (Section 3.3)
│   ├── README.md
│   ├── requirements-gis.txt
│   ├── infer_fullscene_seamless.py            # 50%-overlap 2D triangular-window GeoTIFF orthomosaic inference
│   └── evaluate_fullscene_vectors.py          # Direct 4-CC mask vectorization + STRtree/Hungarian Obj-F1 evaluation
├── models/
│   ├── __init__.py
│   ├── model.py                               # DBEMNet network architecture (Equations 1-9)
│   ├── backbone_loader.py                     # DINOv3 ConvNeXt-Tiny encoder loader
│   ├── dataset.py                             # Multi-task dataset loader & lossless 1-px orthogonal augmentation
│   └── losses.py                              # Joint mask + boundary + signed distance objective (Equations 10-16)
└── splits/
    ├── FHAPD_JS/                              # Spatially independent split for FHAPD_JS (2,411 / 461 / 870)
    │   ├── split_manifest.json
    │   ├── train.txt
    │   ├── val.txt
    │   ├── test.txt
    │   └── prepare_fhapd_js.py
    └── MAENet_UAV_Dataset_2/                  # Scene-disjoint split for MAENet Dataset 2 (18,536 / 4,612 / 5,908)
        ├── split_manifest.json
        ├── train.txt
        ├── val.txt
        ├── test.txt
        ├── parent_512_train.txt
        ├── parent_512_val.txt
        ├── parent_512_test.txt
        └── prepare_maenet_uav2.py
```

---

## 3. Environment Setup

Python `>= 3.10` with PyTorch `>= 2.4` and `transformers >= 4.56.0` (required for `DINOv3ConvNextModel` architecture support):

```bash
pip install -r requirements.txt
```

### Trained Model Checkpoints ([GitHub Release `v1.0`](https://github.com/Mengyuly/DBEMNet/releases/tag/v1.0))

Representative trained **DBEMNet (`31,515,384` parameters = `31.515 M`)** `.pth` checkpoints across all three benchmark datasets (`120.37 MiB` each, pure `state_dict`) are hosted on [**GitHub Releases (`v1.0`)**](https://github.com/Mengyuly/DBEMNet/releases/tag/v1.0):

| Checkpoint Asset (`Release v1.0`) | Benchmark Dataset | GSD | Test Patches | F1 (%) ↑ | IoU (%) ↑ | Fbdy (%) ↑ | HD95 (px) ↓ | GOC ↓ | GUC ↓ | GTC ↓ | MD5 Checksum |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`DBEMNET_JAPD.pth`](https://github.com/Mengyuly/DBEMNet/releases/download/v1.0/DBEMNET_JAPD.pth) | `JAPD` (bg-inclusive test set) | 0.10 m | 9,387 | 92.51 | 86.06 | 41.62 | 44.03 | 0.0773 | 0.1042 | 0.1010 | `5929f2b3b635b2815d021996cca7fa00` |
| [`DBEMNET_FHAPD_JS.pth`](https://github.com/Mengyuly/DBEMNet/releases/download/v1.0/DBEMNET_FHAPD_JS.pth) | `FHAPD_JS` | 1.0 m | 870 | 91.01 | 83.50 | 81.97 | 20.57 | 0.0504 | 0.3883 | 0.2915 | `951d9d5d266a4dc7e0b50183d52a2dc1` |
| [`DBEMNET_MAENET_UAV_DATASET_2.pth`](https://github.com/Mengyuly/DBEMNet/releases/download/v1.0/DBEMNET_MAENET_UAV_DATASET_2.pth) | `MAENet_UAV_Dataset_2` | 2.92 cm | 5,908 | 95.22 | 90.88 | 47.17 | 56.47 | 0.0456 | 0.0768 | 0.0742 | `b575dc3c80fc6873d2c09b37078a604c` |

### Quick-Start Out-of-the-Box Verification (No Full Dataset Download Needed)

1. Download `DBEMNET_FHAPD_JS.pth` and/or `DBEMNET_MAENET_UAV_DATASET_2.pth` from [**GitHub Releases (`v1.0`)**](https://github.com/Mengyuly/DBEMNet/releases/tag/v1.0) into the repository root (or pass `--ckpt /path/to/checkpoint.pth`).
2. Eight public test patches (`4` from `FHAPD_JS` and `4` from `MAENet_UAV_Dataset_2`, `< 1 MB` total) are bundled under `demo/` so checkpoint loading, 7-metric evaluation, and 3-branch multi-task predictions (`Mask`, `Boundary`, `Signed Distance`) can be verified immediately in a few seconds:

```bash
python demo/run_demo.py
```

This prints the quantitative evaluation report and saves 5-column visual comparison figures (`RGB | Ground Truth | Pred Mask Error Overlay | Pred Boundary | Pred Signed Distance`) under `demo/outputs/`.

---

## 4. Benchmark Datasets & Spatially Independent Splits

All datasets use the unified directory layout `{dataset_root}/{train,val,test}/{image,image_label}/*.png` ($256 \times 256$ RGB PNG images and 8-bit binary `{0, 255}` PNG parcel masks):

### 4.1 Public Dataset 1: `FHAPD_JS` (1.0 m GaoFen-2 Satellite Imagery)
- **Original public source**: Fine-grained High-resolution Agricultural Parcel Dataset (*FHAPD*, Jiangsu `JS` subset; Zhao et al., *Computers and Electronics in Agriculture*, 2025).
- **Spatially independent partition** (`splits/FHAPD_JS/`):
  - `train`: **2,411** patches (`JS2`: 1,166 + `JS3`: 1,245)
  - `val`: **461** patches (`JS1` northern block, row indices `0..13`, `y <= 2303`)
  - `test`: **870** patches (`JS1` southern block, row indices `14..27`, `y >= 2431`: 462 + `JS4`: 408)
- **Reconstruct from official `PNG_FHAPD/JS` folder**:
  ```bash
  python splits/FHAPD_JS/prepare_fhapd_js.py \
      --raw-root /path/to/PNG_FHAPD/JS \
      --output-root ./data/FHAPD_JS
  ```

### 4.2 Public Dataset 2: `MAENet_UAV_Dataset_2` (2.92 cm DJI Phantom 4 RTK UAV Imagery)
- **Original public source**: MAENet Dataset 2 (`2classes`, 7,264 parent $512 \times 512$ tiles across 18 UAV survey scenes in Chongqing, China; Huan et al., *IEEE Geoscience and Remote Sensing Letters*, 2022).
- **Strict 18-scene disjoint partition & lossless $2\times2$ quadrant crop** (`splits/MAENet_UAV_Dataset_2/`):
  - `train`: **18,536** patches ($256 \times 256$) from 4,634 parent tiles across **11 scenes** (`1, 4, 9, 10, 11, 12, 13, 16, 18, 19, 21`)
  - `val`: **4,612** patches ($256 \times 256$) from 1,153 parent tiles across **3 scenes** (`2, 6, 15`)
  - `test`: **5,908** patches ($256 \times 256$) from 1,477 parent tiles across **4 scenes** (`3, 7, 14, 17`)
- **Reconstruct from official `2classes` folder**:
  ```bash
  python splits/MAENet_UAV_Dataset_2/prepare_maenet_uav2.py \
      --raw-root /path/to/2classes \
      --output-root ./data/MAENet_UAV_Dataset_2
  ```

### 4.3 `JAPD` (*Jiashan Agricultural Parcels Dataset*, 0.1 m UAV Orthomosaic)
- Due to project collaboration requirements, local geospatial data management regulations governing sub-decimeter UAV orthomosaic imagery, and ongoing related research involving unpublished findings, the raw `JAPD` imagery cannot be hosted on an unrestricted public download platform; requests for academic collaboration may be directed to the corresponding author. Full reproducibility of DBEMNet can be directly verified on both public benchmarks (`FHAPD_JS` and `MAENet_UAV_Dataset_2`) using the scripts, split manifests, and checkpoints provided in this repository.

---

## 5. Evaluation

Evaluating a trained DBEMNet `.pth` checkpoint requires **no separate DINOv3 pretraining weight download** (the ConvNeXt-Tiny backbone graph is built directly from `configs/dinov3-convnext-tiny/config.json` and populated from the checkpoint with `strict=True`):

```bash
python evaluate.py \
    --data-root ./data/FHAPD_JS \
    --ckpt ./DBEMNET_FHAPD_JS.pth \
    --output-md ./outputs/fhapd_js_eval.md \
    --output-json ./outputs/fhapd_js_eval.json

python evaluate.py \
    --data-root ./data/MAENet_UAV_Dataset_2 \
    --ckpt ./DBEMNET_MAENET_UAV_DATASET_2.pth \
    --output-md ./outputs/maenet_uav2_eval.md \
    --output-json ./outputs/maenet_uav2_eval.json
```

For **continuous large-scene GeoTIFF seamless stitching, direct four-connected mask vectorization, and vector-polygon parcel evaluation** (`Obj-F1@50`, `Obj-F1@75`, `mIoU@50`, `Clean 1:1`, and `Vector GOC/GUC/GTC`; Manuscript Section 2.4 & Section 3.3 / Table 7), see [`fullscene_vector_eval/README.md`](fullscene_vector_eval/README.md).

---

## 6. Training

To train DBEMNet from **DINOv3 LVD-1689M** pretrained weights, place `config.json` and `model.safetensors` from `facebook/dinov3-convnext-tiny-pretrain-lvd1689m` under `./weights/dinov3-convnext-tiny-pretrain-lvd1689m` (or pass `--dinov3-pretrained` with a local folder or Hugging Face Hub ID):

```bash
python train.py \
    --data-root ./data/FHAPD_JS \
    --dinov3-pretrained ./weights/dinov3-convnext-tiny-pretrain-lvd1689m \
    --output-dir ./runs/dbemnet_fhapd_js_seed42 \
    --epochs 100 \
    --batch-size 16 \
    --backbone-lr 1e-5 \
    --decoder-lr 1e-4 \
    --seed 42
```
