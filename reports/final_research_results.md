# Final Research Results — Industrial Rubber Defect Detection (IRuDD)

This document consolidates the verified, leak-free experimental results across **dataset auditing**, **YOLO11s supervised detection**, **frozen DINOv2 similarity**, and **full-split Anomalib PatchCore anomaly localization proxy evaluation**. No numbers are fabricated; all denominators and limitations are stated explicitly.

---

## 1. Dataset & Leak-Free Split Summary

- **Dataset**: IRuDD (`D:\Industry\archive\IRuDD`, read-only) — **`20,828`** RGB JPEGs (`1280 × 960 px`), **`66,492`** single-class (`0: defect`) bounding boxes, **`119`** undocumented empty-label images (preserved untouched, not confirmed defect-free), **`0`** corrupted, **`0`** exact MD5 duplicates.
- **Refined grouping**: **`79`** leak-free acquisition groups built via central rubber-strip ROI residuals + vertical-shift bbox tracking (`99.11%` match at `gap = 1` vs. `13.16%` at `gap > 15`) + ID-gap breaks.
- **Split (`seed = 42`)**: Train `14,565` (`58` groups, `47,423` boxes, `92` empty) | Val `3,131` (`10` groups, `9,526` boxes, `17` empty) | Test `3,132` (`11` groups, `9,543` boxes, `10` empty). **`0`** group/MD5/sequence overlap, **`0`** adjacent `±1` or `±5` frames across splits.
- **Leakage in random splitting (ICECCME 2026 baseline)**: A random 80/10/10 split leaks **`96.30%`** of test frames at `±1` (**`99.95%`** at `±5`), explaining the ~50-point gap between published random-split headlines (`96.5–98.1%` mAP@50) and honest unseen-group performance.

---

## 2. YOLO11 Detection Metrics (Supervised Object Detection)

Evaluated strictly on the untouched **`3,132`-image test set** (`9,543` boxes):

| Model | Params | `imgsz` | Val mAP@50 | Test Precision | Test Recall | Test F1 (best) | **Test mAP@50** | **Test mAP@50-95** | Batch-1 ms/img (FPS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `yolo11n_640_baseline` (full train) | 2.60M | 640 | `0.4535` | 0.5404 | 0.4646 | 0.5001 | `0.4438` | `0.1548` | 13.90 ms (71.9) |
| `yolo11s_640_strided4` (stride-4) | 9.43M | 640 | `0.5118` | **0.5459** | 0.4787 | **0.5113** | `0.4569` | `0.1649` | **13.19 ms (75.8)** |
| **`yolo11s_960_strided4`** (stride-4) | 9.43M | **960** | **`0.5530`** | 0.5184 | **0.4910** | 0.5050 | **`0.4629`** | **`0.1673`** | 18.15 ms (55.1) |

- At operating point `conf=0.25, IoU≥0.50`: `TP=4,267`, `FP=3,213`, `FN=5,276` (`P=0.5705`, `R=0.4471`, `F1=0.5013`).
- Checkpoint SHA-256: `95CC2EADC7B1C7B5FDB4051591D19224DEA8EF30A190D25DF7016F9A7317F926` (`18.32 MB`).

---

## 3. PatchCore Bounding-Box Proxy Localization Metrics (Full Splits)

- **Training**: Official `anomalib 2.9.1` `PatchcoreModel` (`wide_resnet50_2`, `layer2+layer3`, `num_neighbors=9`, CUDA `KCenterGreedy` `1%` coreset, `seed=42`) on **`1,400`** balanced **candidate-normal** patches (`25`/group × `56` non-empty training groups; **`0`** val/test overlap; **`0`** annotation overlaps; **`0`** YOLO-rejected) → `[10,976, 1,536]` memory bank (`64.31 MB`, SHA-256 `A62D0392581F237AE8D8F282E887E716F36400B415626242D202ACEA1C69C093`).
- **Thresholds frozen strictly from `val` subset** (`vmin=28.4121`, `vmax=54.4283`, `pixel_threshold=45.3057`, `image_threshold=64.9385`).
- **Coverage**: **`3,131 / 3,131` val** (`9,510` boxes in ROI; `16` outside in Group `75`) and **`3,132 / 3,132` test** (`9,543 / 9,543` boxes in ROI); **`0` failures**.

| Bounding-Box Proxy Metric *(NOT pixel AUROC/Dice/IoU)* | **Full Val (`3,131` imgs, `9,510` boxes)** | **Full Test (`3,132` imgs, `9,543` boxes)** |
|---|---:|---:|
| Inside-box mean anomaly score | `38.6241` | **`37.9541`** |
| Local 24-px ring mean score | `37.7565` | `37.0483` |
| Outside-ROI mean score | `35.6664` | `35.4024` |
| **Cohen's `d` (inside vs. outside ROI)** | **`1.1101`** | **`1.0488`** |
| Boxes `inside mean > 24-px ring` | `7,805 / 9,510` (`82.07%`) | **`7,849 / 9,543` (`82.25%`)** |
| Boxes `max ≥ frozen pixel thr (45.3057)` | `841 / 9,510` (`8.84%`) | **`610 / 9,543` (`6.39%`)** |
| Top-5% / Top-10% hottest ROI pixels hit any GT | `32.51%` / `58.00%` | **`28.58%` / `56.55%`** |
| Mean inference time (RTX 5070) | `36.68 ms/img` | **`36.60 ms/img`** |

### Full-Test Size-Stratified Complementarity (`3,132` Images, `9,543` Boxes)
*(Canonical YOLO float-area vs. PatchCore integer pixel-slice rounding reconciled in [final_metric_consistency_audit.md](file:///D:/Industry/industrialll/reports/patchcore/final_metric_consistency_audit.md); Image `5275` is the single box crossing `9,216 px²`.)*

| Defect Size | **YOLO11s Recall (`conf=0.25`)** | **PatchCore `inside > 24-px ring`** | **PatchCore `max ≥ frozen thr`** |
|---|---:|---:|---:|
| **Small (`≤1,024 px²`)** | **`3,997 / 8,550` (`46.75%`)** | `6,897 / 8,549` (`80.68%`) | `385 / 8,549` (`4.50%`) |
| **Medium (`1,024–9,216 px²`)** | `270 / 964` (`28.01%`) | **`922 / 964` (`95.64%`)** | `197 / 964` (`20.44%`) |
| **Large (`>9,216 px²`)** | **`0 / 29` (`0.00%`)** | **`30 / 30` (`100.00%`)** *(`29/29` float)* | **`28 / 30` (`93.33%`)** *(`28/29 = 96.55%` float)* |

---

## 4. Image-Level Threshold Results (Uncalibrated Diagnostic Only)

- **Val**: `1,087 / 3,131` (**`34.72%`**) > `64.9385` (empty mean `63.14` vs. non-empty `64.45`).
- **Test**: `213 / 3,132` (**`6.80%`**) > `64.9385` (empty mean `63.65` vs. non-empty `62.82`).
- **Cause**: **`50/50` (`100%`)** sampled exceedances in both splits peak inside the **outer 22% static camera fixture zone**, not on rubber defects. Therefore `image_threshold` is a **fixture-dominated diagnostic**, not a valid defect alarm without rubber foreground masking.

---

## 5. DINOv2 Representation Summary (`facebook/dinov2-base`, Frozen)

Tested on `603` diverse test images / `1,134` defect regions (`11` test groups):
- `whole_image_cls`: collapsed by static fixture (`mean cos = 0.9073 ± 0.0527`, `99.67%` top-1 same-group).
- **`defect_crop_cls`**: best representation (`mean cos = 0.5641 ± 0.1280`, lowest group gap `0.0427`, **`89.72%`** cross-group top-5 size consistency vs. `78.61%` random).
- Unsupervised K-means (`k = 4`, cosine sil `0.1650`) spans `9/11` groups per cluster (group sil `-0.1091`), visually separating medium/large anomalies without labels (not claimed as verified defect types).

---

## 6. Qualitative Heatmap Observations

- **IRuDD test set** (`test_representative_grid.png`): Strong hotspots directly hit real oval defects (`ID 8784`), cracks (`ID 22012`), and large rough surface patches (`ID 2309`, `5237–5244`) that YOLO11s missed, while outer white fixture/wall corners produce prominent red false-alarm blobs.
- **External out-of-distribution dark rubber sheet** (`external_rubber_..._combined.jpg`, `full_frame_roi=true`): Both YOLO11s (`defect 0.79`, `defect 0.38`) and PatchCore (deep-red hotspots + yellow contours) independently highlighted the circular pit and diagonal scratch in `118.24 ms` total.

---

## 7. Key Limitations to Disclose

1. **No pixel segmentation masks**: Zero pixel AUROC, Dice, or segmentation IoU claimed — PatchCore evaluation is strictly bounding-box proxy evaluation.
2. **Weakly supervised candidate-normal bank**: IRuDD lacks verified normal images (`119` empty labels unverified). Undetected defects may remain in the 1,400-patch bank.
3. **Fixture contamination**: Static fixture edges dominate PatchCore image-level max scores (`100%` of sampled exceedances).
4. **Uncalibrated scores**: YOLO confidence and PatchCore anomaly distance are distinct, uncalibrated scores — never probabilities, never fused.
5. **Small large-defect sample (`n = 29` float / `30` int in test)**: Always report exact counts alongside percentages.
6. **Annotation noise**: Unannotated real faint defects exist (confirmed in both YOLO false-positive inspection and YOLO-assisted PatchCore screening).
