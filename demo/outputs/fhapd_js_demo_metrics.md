# DBEMNet Evaluation Report — `FHAPD_JS_demo (4 patches)` (`test`, Standard FP32)

- **Evaluated at**: `2026-12-22T23:26:24+08:00`
- **Architecture**: `DBEMNet` (`31,515,384` params = `31.515 M`)
- **Test patches**: `4` total (`4` foreground-containing + `0` pure-background)

## 1. Main Metrics (All Test Patches, 4-Connected Object Protocol)

| Checkpoint | F1 (%) ↑ | IoU (%) ↑ | Fbdy (%) ↑ | HD95 (px) ↓ | GOC ↓ | GUC ↓ | GTC ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `DBEMNET_FHAPD_JS.pth` | 89.55 | 81.07 | 74.24 | 25.57 | 0.0433 | 0.3913 | 0.2922 |
