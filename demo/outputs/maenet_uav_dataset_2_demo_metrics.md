# DBEMNet Evaluation Report — `MAENet_UAV_Dataset_2_demo (4 patches)` (`test`, Standard FP32)

- **Evaluated at**: `2026-12-22T23:26:26+08:00`
- **Architecture**: `DBEMNet` (`31,515,384` params = `31.515 M`)
- **Test patches**: `4` total (`4` foreground-containing + `0` pure-background)

## 1. Main Metrics (All Test Patches, 4-Connected Object Protocol)

| Checkpoint | F1 (%) ↑ | IoU (%) ↑ | Fbdy (%) ↑ | HD95 (px) ↓ | GOC ↓ | GUC ↓ | GTC ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `DBEMNET_MAENET_UAV_DATASET_2.pth` | 93.19 | 87.26 | 42.23 | 77.36 | 0.0325 | 0.3052 | 0.2265 |
