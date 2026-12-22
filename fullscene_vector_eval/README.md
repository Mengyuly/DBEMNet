# Continuous Large-Scene Seamless Inference & Vector-Polygon Parcel Evaluation

This subdirectory implements the continuous orthomosaic seamless stitching, direct four-connected binary-mask vectorization, and vector-polygon parcel evaluation protocol described in **Section 2.4** (Equation 30) and **Section 3.3** (Table 7) of the **DBEMNet** manuscript.

---

## 1. Additional GIS Dependencies

Install the geospatial dependencies alongside the root `requirements.txt`:

```bash
pip install -r fullscene_vector_eval/requirements-gis.txt
```

---

## 2. Step 1 — Seamless 50%-Overlap GeoTIFF Orthomosaic Inference

`infer_fullscene_seamless.py` streams horizontal strips from an RGB GeoTIFF orthomosaic, runs `256 x 256` sliding-window FP32 inference with **50% overlap (`stride = 128`)** and a **2D linear triangular-window blending kernel** to eliminate tile-seam artifacts, and outputs a georeferenced LZW-compressed `uint8` foreground probability GeoTIFF (`{prefix}_mask_prob.tif`):

```bash
# Option A: Seamless inference over an entire RGB GeoTIFF orthomosaic
python fullscene_vector_eval/infer_fullscene_seamless.py \
    --image-tif /path/to/orthomosaic.tif \
    --ckpt ./checkpoints/DBEMNET_JAPD.pth \
    --output-dir ./outputs/fullscene \
    --prefix dbemnet

# Option B: Restrict inference to a tile-grid bounded test AOI (img_col_<c>_row_<r>.png)
python fullscene_vector_eval/infer_fullscene_seamless.py \
    --image-tif /path/to/orthomosaic.tif \
    --tile-grid-dir /path/to/dataset/test/image \
    --x-offset-px 0 \
    --y-offset-px 0 \
    --export-tile-gt \
    --ckpt ./checkpoints/DBEMNET_JAPD.pth \
    --output-dir ./outputs/fullscene \
    --prefix dbemnet
```

---

## 3. Step 2 — Direct Four-Connected Parcel Vectorization & Vector-Polygon Evaluation

`evaluate_fullscene_vectors.py` thresholds `{prefix}_mask_prob.tif` at `0.5`, directly vectorizes contiguous four-connected foreground regions into georeferenced polygons (`.gpkg`), uniformly filters small isolated noise polygons (`area >= 50 m^2`), and evaluates against reference parcel polygons (`--gt-vector`, `.gpkg` or `.shp`) using planar polygon areas (`m^2`), `STRtree` spatial indexing, and **optimal 1-to-1 Hungarian matching** on pairwise polygon IoU (`Obj-F1@50`, `Obj-F1@75`, `mIoU@50`, `Clean 1:1`, `Vector GOC`, `Vector GUC`, and `Vector GTC`):

```bash
python fullscene_vector_eval/evaluate_fullscene_vectors.py \
    --mask-prob-tif ./outputs/fullscene/dbemnet_mask_prob.tif \
    --gt-vector /path/to/gt_test_parcels.gpkg \
    --valid-aoi-tif ./outputs/fullscene/valid_aoi.tif \
    --gt-mask-tif ./outputs/fullscene/gt_mask_1px.tif \
    --output-dir ./outputs/fullscene \
    --prefix dbemnet \
    --min-area-m2 50.0
```
