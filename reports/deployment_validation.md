# Deployment Validation Report — `gowtham1867/rubber`

**Date:** 2026-12-27  
**Model version:** `irudd-yolo11s-patchcore-v1.0.0`  
**Package location:** Standalone repository (`D:\Industry\gitclonerubber`)  
**Training performed during deployment:** **None** (existing immutable artifacts packaged directly).

---

## 1. Deployed Model Artifacts & Checksums

| Artifact | Path | Size | SHA-256 | Verified |
|---|---|---:|---|---|
| YOLO11s detector | `models/yolo/best.pt` | `18.32 MB` (`19,208,602` bytes) | `95CC2EADC7B1C7B5FDB4051591D19224DEA8EF30A190D25DF7016F9A7317F926` | YES |
| PatchCore memory bank | `models/patchcore/patchcore_irudd_bank.pt` | `64.31 MB` (`67,438,916` bytes) | `A62D0392581F237AE8D8F282E887E716F36400B415626242D202ACEA1C69C093` | YES |
| Frozen thresholds | `models/patchcore/frozen_thresholds.json` | `<1 KB` | `931FD240C43D62BE22ABFB9057667C63C15A6321C63541C4D09A7B7683D7E876` | YES |

- **Class mapping:** `{0: "defect"}` (single class).
- **PatchCore memory bank shape:** `[10,976, 1,536]`, `float32` (`wide_resnet50_2`, `layer2+layer3`, `num_neighbors=9`).
- **Frozen thresholds:** `heatmap_vmin=28.4121`, `heatmap_vmax=54.4283`, `pixel_threshold_frozen=45.3057`, `image_threshold_frozen=64.9385`.
- **Generic backbone note:** `wide_resnet50_2.racm_in1k` (`~263 MB`) is downloaded and cached automatically by `timm`/Hugging Face Hub on first PatchCore load.
- **Git storage strategy:** Both `.pt` files are below GitHub's `100 MB` single-file hard limit (`18.32 MB` and `64.31 MB`), so they are committed directly as normal Git binary objects (no `git-lfs` prerequisite, works with both `git clone` and GitHub "Download ZIP", avoids free-tier LFS bandwidth quota blocks).

---

## 2. Automated Validation Results (`tests/test_inference.py`)

| Test | Result | Actual Details |
|---|---|---|
| 1. Artifact & SHA-256 verification | **PASS** | `best.pt`, `patchcore_irudd_bank.pt`, `frozen_thresholds.json`, class map, and threshold keys all verified |
| 2. Training independence & portability | **PASS** | All `9` modules in `inference/` and `api/` scanned — zero `.train(`, `optimizer`, `backward(`, `KCenterGreedy`, hardcoded `D:\Industry`, or `archive/IRuDD` references |
| 3. External rubber sample (CUDA) | **PASS** | `examples/input/external_sample.jpg` (`1011×638`, `full_frame_roi=True`): YOLO **`2` detections** (`0.7911`, `0.3972`), PatchCore **`70.4166`** (`anomaly_detected=true`, `12.03%` pixels ≥ `45.3057`); all 5 visualizations generated |
| 4. IRuDD test sample `8784` (CUDA) | **PASS** | `examples/input/irudd_test_8784.jpg` (`1280×960`, default ROI `[192, 0, 1088, 960]`): YOLO **`1` detection** (`0.6183`), PatchCore **`62.7712`** (`anomaly_detected=false`, `2.69%` pixels ≥ `45.3057`), warmed **`106.97 ms`** |
| 5. Singleton reuse & edge cases | **PASS** | Grayscale & RGBA converted cleanly, `20×20` rejected (`ValueError`), missing file rejected (`FileNotFoundError`), model object identities reused across calls (`46.49 ms` warmed without saving visuals) |
| 6. CPU fallback | **PASS** | Forced `device="cpu"` on external sample: YOLO **`2` detections** (`174.90 ms`), PatchCore **`70.4236`** (`428.11 ms`) — matches CUDA (`70.4166`) within `0.007` float tolerance |
| 7. FastAPI endpoints | **PASS** | `GET /health`, `POST /predict` (with `include_base64=true`), `POST /predict/yolo`, `POST /predict/patchcore`, `POST /predict/batch` (`2` files), static `GET /outputs/...` (`200 OK`), invalid bytes (`400`), missing file (`422`) |

### Clean Independent Virtual Environment Test
- **Environment:** Fresh CPython `3.12.16` CPU-only virtualenv created strictly from `requirements.txt` (zero access to `.venv`, `.venv_patchcore`, or `D:\Industry\archive\IRuDD`).
- **Installed versions:** `torch==2.16.0`, `torchvision==0.29.2`, `ultralytics==8.4.262`, `anomalib==2.9.1`, `timm==1.0.32`, `fastapi==0.168.5`, `uvicorn==0.58.0` (`96` packages resolved cleanly).
- **`scripts/verify_model.py`:** **PASS** (`ALL ARTIFACT CHECKS PASSED.`).
- **`scripts/run_inference.py --image examples/input/external_sample.jpg --full-frame-roi --device cpu --no-save-visuals`:** **PASS** (exit code `0`) — YOLO `2` detections (`0.7911`, `0.3971`, **`209.74 ms`** CPU), PatchCore **`70.4236`** (`anomaly_detected=true`, `12.04%` pixels ≥ `45.3057`, **`425.52 ms`** CPU), total **`650.80 ms`**.
- **Cleanup:** Temporary virtualenv deleted immediately after verification.
