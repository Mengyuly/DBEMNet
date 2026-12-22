# Trained DBEMNet Model Checkpoints

Representative trained **DBEMNet (`31,515,384` parameters = `31.515 M`)** `.pth` checkpoints across all three benchmark datasets (`120.37 MiB` each, pure `state_dict` with 354 parameter/buffer tensors):

| Checkpoint File | Benchmark Dataset | Resolution (GSD) | Test Patches | F1 (%) ↑ | IoU (%) ↑ | Fbdy (%) ↑ | HD95 (px) ↓ | GOC ↓ | GUC ↓ | GTC ↓ | MD5 Checksum |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`DBEMNET_JAPD.pth`](https://github.com/Mengyuly/DBEMNet/releases/download/v1.0.0/DBEMNET_JAPD.pth) | `JAPD` (bg-inclusive test set) | 0.10 m (UAV RGB) | 9,387 | 92.51 | 86.06 | 41.62 | 44.03 | 0.0773 | 0.1042 | 0.1010 | `5929f2b3b635b2815d021996cca7fa00` |
| [`DBEMNET_FHAPD_JS.pth`](https://github.com/Mengyuly/DBEMNet/releases/download/v1.0.0/DBEMNET_FHAPD_JS.pth) | `FHAPD_JS` | 1.0 m (GaoFen-2 RGB) | 870 | 91.01 | 83.50 | 81.97 | 20.57 | 0.0504 | 0.3883 | 0.2915 | `951d9d5d266a4dc7e0b50183d52a2dc1` |
| [`DBEMNET_MAENET_UAV_DATASET_2.pth`](https://github.com/Mengyuly/DBEMNet/releases/download/v1.0.0/DBEMNET_MAENET_UAV_DATASET_2.pth) | `MAENet_UAV_Dataset_2` | 2.92 cm (UAV RTK RGB) | 5,908 | 95.22 | 90.88 | 47.17 | 56.47 | 0.0456 | 0.0768 | 0.0742 | `b575dc3c80fc6873d2c09b37078a604c` |

## Download Instructions

Because each `.pth` checkpoint (`120.37 MiB`) exceeds GitHub's 100 MB per-file Git tree limit, all three trained checkpoints are hosted **uncompressed** on [**GitHub Releases (`v1.0.0`)**](https://github.com/Mengyuly/DBEMNet/releases/tag/v1.0.0). Download them directly into this `checkpoints/` directory:

```bash
# Linux / macOS (or download directly via browser from the table links above)
curl -L -o checkpoints/DBEMNET_JAPD.pth \
    https://github.com/Mengyuly/DBEMNet/releases/download/v1.0.0/DBEMNET_JAPD.pth
curl -L -o checkpoints/DBEMNET_FHAPD_JS.pth \
    https://github.com/Mengyuly/DBEMNet/releases/download/v1.0.0/DBEMNET_FHAPD_JS.pth
curl -L -o checkpoints/DBEMNET_MAENET_UAV_DATASET_2.pth \
    https://github.com/Mengyuly/DBEMNet/releases/download/v1.0.0/DBEMNET_MAENET_UAV_DATASET_2.pth
```

> **Notes**:
> 1. To keep the release compact while enabling direct out-of-the-box verification across all benchmarks, one representative trained checkpoint is archived per dataset, while independent multi-seed training runs (`mean ± std`) can be reproduced via `train.py --seed`.
> 2. **Offline evaluation**: Both `evaluate.py` and `demo/run_demo.py` instantiate the ConvNeXt-Tiny backbone graph directly from `../configs/dinov3-convnext-tiny/config.json` and load the `.pth` checkpoint with `strict=True`, requiring **no external foundation weight download**.
