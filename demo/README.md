# Quick-Start Demo Samples & One-Click Multi-Task Visualization

This directory bundles **8 real public-benchmark test patches** (`731 KB` total) so reviewers and researchers can verify offline checkpoint loading, quantitative metric computation, and 3-branch multi-task inference (`Mask` + `Boundary` + `Signed Distance`) in **under 5 seconds** without downloading the full multi-gigabyte datasets first:

- `demo/FHAPD_JS/test/` — 4 representative $256 \times 256$ GaoFen-2 (1.0 m) satellite test patches from the spatially independent `FHAPD_JS` test split (`2` from `JS1` southern block + `2` from `JS4`).
- `demo/MAENet_UAV_Dataset_2/test/` — 4 representative $256 \times 256$ DJI Phantom 4 RTK (2.92 cm) UAV test patches from the scene-disjoint `MAENet_UAV_Dataset_2` test split (`1` patch from each of the 4 disjoint test survey scenes: `3`, `7`, `14`, and `17`).

---

## Usage

From the repository root (after downloading the trained `.pth` weights from [GitHub Releases (`v1.0`)](https://github.com/Mengyuly/DBEMNet/releases/tag/v1.0)):

```bash
# 1. Auto-detect .pth checkpoints placed in the repository root and generate metrics + 5-column visual PNGs
python demo/run_demo.py

# 2. Run on a specific sample subset with an explicit checkpoint
python demo/run_demo.py \
    --dataset FHAPD_JS \
    --ckpt ./DBEMNET_FHAPD_JS.pth \
    --output-dir ./demo/outputs

python demo/run_demo.py \
    --dataset MAENet_UAV_Dataset_2 \
    --ckpt ./DBEMNET_MAENET_UAV_DATASET_2.pth \
    --output-dir ./demo/outputs

# 3. Or run the main benchmark evaluator directly on either sample folder
python evaluate.py \
    --data-root ./demo/FHAPD_JS \
    --ckpt ./DBEMNET_FHAPD_JS.pth
```

Outputs saved under `demo/outputs/`:
- `{dataset}_demo_visualization.png`: 5-column visual comparison (`RGB Input | Ground-Truth Mask | Predicted Mask Error Overlay [Green=TP, Red=FP, Blue=FN] | Predicted Boundary Probability | Predicted Signed Distance Map`).
- `{dataset}_demo_metrics.md` & `{dataset}_demo_metrics.json`: Pixel-level (`F1`, `IoU`), boundary-level (`Fbdy`, `HD95`), and 4-connected object-level (`GOC`, `GUC`, `GTC`) metrics on the sample set.
