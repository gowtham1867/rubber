# DINOv2 Deployment Validation Report

**Date:** 2026-12-27  
**Model:** `facebook/dinov2-base` (Meta AI ViT-B/14, `768`-d, `patch_size=14`, **frozen pretrained**)  
**Decision from audit:** `REUSE EXISTING EXPERIMENT` (see [dinov2_training_audit.md](dinov2_training_audit.md)) — no retraining or fine-tuning performed.

---

## 1. Environment Details

- **Python:** `3.12.16`
- **Inference venv used for validation:** `D:\Industry\industrialll\.venv_patchcore`
- **Packages:** `torch==2.11.0+cu128`, `transformers==5.27.1` *(7 pure additive packages installed; zero existing packages modified)*, `ultralytics==8.4.262`, `anomalib==2.9.1`, `fastapi==0.168.5`
- **Hardware:** NVIDIA GeForce RTX 5070 Laptop GPU (`8 GB` VRAM, CUDA `12.8`) + CPU fallback verified
- **HF backbone cache:** `facebook/dinov2-base` (`330.30 MB` `model.safetensors`, auto-downloaded by `transformers`, not committed to Git)

---

## 2. Deployed Reference Artifacts & SHA-256 Checksums

| Artifact | Path | Size | SHA-256 | Verified |
|---|---|---:|---|---|
| Defect-crop embeddings | `models/dinov2/defect_crop_cls.npy` | `3.32 MB` (`3,483,776` B) | `24C212D624D58A23D02289D141E8107EC926670E02E1AF5978FA1FDF2507FE9D` | YES |
| Defect metadata (sanitized) | `models/dinov2/defect_index_metadata.csv` | `0.13 MB` (`135,190` B) | `6C6808958F3EE28114BA00219BC11FA398F62CD7BB44FD741BC7524DE5A19004` | YES |
| Whole-image embeddings | `models/dinov2/whole_image_cls.npy` | `1.77 MB` (`1,852,544` B) | `E9B8C4E15887CD172235CA2F2C7AC029CBD19039316003E877BC285A9857CAB0` | YES |
| Whole-image metadata (sanitized) | `models/dinov2/whole_image_index_metadata.csv` | `0.02 MB` (`16,323` B) | `437302F7811DE995A2325EE4737231DDE7FEB172BECE5A6905D541AED56E4DEA` | YES |

*Sanitization note:* Absolute local `path` columns (`D:/Industry/archive/IRuDD/...`) were removed from both deployed CSVs; `.npy` embedding tensors are byte-for-byte identical to Phase 4 (`mean L2 norm = 1.000000`, `100%` finite).

---

## 3. Exact Validation Command & Results

```powershell
python scripts/verify_model.py
python tests/test_inference.py
```

| Check | Result | Actual Details |
|---|---|---|
| Artifact & SHA-256 check (`7` files: YOLO + PatchCore + DINOv2) | **PASS** | `ALL ARTIFACT CHECKS PASSED.` |
| Static training-independence & portability audit | **PASS** | `10` modules in `inference/` & `api/` clean (no `.train(`, `optimizer`, `backward(`, `KCenterGreedy`, hardcoded `D:\Industry`, or `archive/IRuDD`) |
| DINOv2 CUDA `whole_image` (`external_sample.jpg`) | **PASS** | `max_cosine_similarity = 0.2417`, `l2_norm = 1.0`, `is_finite = true`, `1009.26 ms` (cold) |
| DINOv2 CUDA `crop` (`external_sample.jpg`, pit `292,205,320,231`) | **PASS** | `max_cosine_similarity = 0.3811`, `cluster = 0` (`4/5`), `116.92 ms` (direct) / **`28.61 ms`** (warmed API) |
| DINOv2 CUDA `crop` (`irudd_test_8784.jpg`, `559,12,605,67`) | **PASS** | **`max_cosine_similarity = 0.9754`**, `top1_group = 43`, **`22.19 ms`** |
| DINOv2 CPU fallback `crop` (`external_sample.jpg`) | **PASS** | `max_cosine_similarity = 0.3806` (matches CUDA within `0.0005`), `133.85 ms` |
| DINOv2 full vector (`include_embedding=true`) | **PASS** | Length `768`, all values finite |
| FastAPI `GET /health` | **PASS** | Reports `available_components: ['yolo11s', 'patchcore', 'dinov2']`, `dinov2_artifacts_exist: true`, then `dinov2_loaded: true` after first call |
| FastAPI `POST /predict/dinov2` | **PASS** | `crop`, `whole_image`, `400` bad image, `400` bad `crop_box`, `422` missing file |
| YOLO11s & PatchCore regression | **PASS** | External: YOLO `2` dets, PatchCore `70.4166` (CUDA) / `70.4236` (CPU); IRuDD `8784`: YOLO `1` det, PatchCore `62.7712` (`119.06 ms`); `/predict`, `/predict/yolo`, `/predict/patchcore`, `/predict/batch`, static `/outputs` all OK |

---

## 4. Limitations

- **Frozen representation only:** No fine-tuning, no detection head, no detection mAP, and no calibrated defect probability.
- **Unsupervised clusters (`0–3`):** K-means groupings reflect visual/contextual properties across groups — not verified defect classes.
- **First-run download:** Teammates need internet once for `transformers` to cache `facebook/dinov2-base` (`~330 MB`).
- **Whole-image fixture sensitivity:** Static camera fixtures inflate whole-image similarity on IRuDD frames (`mean cos = 0.9073`).
