# Setup Guide — Industrial Rubber Defect Detection

> **Important:** No model training, fine-tuning, dataset preparation, or experimentation is required on your laptop. This repository already contains the completed inference code, trained YOLO11s weights, saved PatchCore memory bank, and frozen thresholds.

---

## A. Project Overview

This backend inspects RGB rubber surface images using two complementary pre-trained models:

1. **YOLO11s (`models/yolo/best.pt`)** — Localizes defects with bounding boxes and confidence scores (single class: `defect`).
2. **Anomalib PatchCore (`models/patchcore/patchcore_irudd_bank.pt`)** — Computes an anomaly-distance score and pixel-aligned anomaly heatmap highlighting unusual surface regions (including large rough patches YOLO may miss).

You can use it directly from Python (`inference.predictor.RubberDefectPredictor`), from the command line (`scripts/run_inference.py`), or via the FastAPI REST server (`api/app.py`).

---

## B. Prerequisites

- **OS:** Windows 10/11, Linux, or macOS.
- **Python:** `3.10`, `3.11`, or `3.12` (tested on `3.12.16`).
- **Git:** Any modern version (`git-lfs` is **not** required).
- **GPU (optional):** NVIDIA GPU with CUDA for fast inference (~18–40 ms/image).
- **CPU fallback:** Automatically used if CUDA is unavailable (slower, no GPU required).
- **Disk space:** ~3.5 GB free (PyTorch + dependencies + `~263 MB` cached ImageNet `wide_resnet50_2` backbone downloaded on first PatchCore run).
- **Internet on first run:** Needed only once to install pip packages and allow `timm` to download the generic ImageNet `wide_resnet50_2` backbone (`~263 MB`). After that, inference runs completely offline.

---

## C. Clone the Repository

```bash
git clone https://github.com/gowtham1867/rubber.git
cd rubber
```

---

## D. Create a Virtual Environment

```bash
python -m venv venv
```

Activate on **Windows (PowerShell or CMD)**:

```bash
venv\Scripts\activate
```

Activate on **Linux / macOS**:

```bash
source venv/bin/activate
```

---

## E. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Optional — NVIDIA GPU users:** Install CUDA-enabled PyTorch before (or instead of) the default PyPI wheel. Example for CUDA 12.8:

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

---

## F. Verify Model Files

Confirm all trained artifacts exist and match their exact SHA-256 checksums:

```bash
python scripts/verify_model.py
```

Expected output ends with:

```text
ALL ARTIFACT CHECKS PASSED.
```

*(Both `.pt` files are under GitHub's 100 MB limit and are stored directly inside this repo — no separate download URL or `git lfs pull` is needed.)*

---

## G. Run a Prediction (CLI)

Run on the bundled external rubber sample image:

```bash
python scripts/run_inference.py --image examples/input/external_sample.jpg --full-frame-roi
```

Run on the bundled IRuDD test-split frame (uses the default IRuDD central strip ROI):

```bash
python scripts/run_inference.py --image examples/input/irudd_test_8784.jpg
```

Force CPU mode explicitly if desired:

```bash
python scripts/run_inference.py --image examples/input/external_sample.jpg --full-frame-roi --device cpu
```

Generated visualization images (`_original.jpg`, `_yolo.jpg`, `_heatmap.jpg`, `_overlay.jpg`, `_combined.jpg`) are saved under `outputs/`.

---

## H. Run the Backend API

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Verify the server is live:

- Health check: `http://localhost:8000/health`
- Interactive Swagger docs: `http://localhost:8000/docs`

Test with `curl`:

```bash
curl http://localhost:8000/health
curl -X POST "http://localhost:8000/predict?full_frame_roi=true" -F "file=@examples/input/external_sample.jpg"
```

---

## I. Connect the Frontend

See **[FRONTEND_INTEGRATION.md](FRONTEND_INTEGRATION.md)** for full API specs, exact JSON response examples, JavaScript `fetch()` snippet, bounding-box/heatmap rendering, static `/outputs` URLs, `include_base64=true`, and error handling.

---

## J. Troubleshooting

| Issue | Fix |
|---|---|
| `Missing model weights` / checksum mismatch | Re-run `python scripts/verify_model.py`; if files are corrupted or missing, re-clone the repo. |
| `wide_resnet50_2` download fails on first PatchCore run | Ensure internet access once so `timm` can cache `timm/wide_resnet50_2.racm_in1k` (`~263 MB`). YOLO-only (`/predict/yolo`) works offline immediately. |
| CUDA out-of-memory / driver mismatch | Pass `--device cpu` (CLI) or install CPU-only `torch` wheel. Models fall back to CPU automatically when CUDA is unavailable. |
| `Could not decode image` (`400`) | Upload a valid JPEG, PNG, BMP, TIFF, or WebP image between `64×64` and `8000×8000` pixels. |
| Port `8000` already in use | Start on another port: `uvicorn api.app:app --host 0.0.0.0 --port 8001`. |
| First request takes ~2–4 seconds | Normal lazy initialization: models load once on the first request and stay in memory for subsequent fast predictions. |
| Slow CPU inference | Expected — PatchCore Wide ResNet-50-2 takes a few seconds per image on CPU versus ~35–40 ms on an RTX GPU. |

---

## K. Important Clarification

**No model training, fine-tuning, dataset preparation, or experimentation is required on your laptop.** This repository contains the completed inference implementation, trained YOLO11s checkpoint, saved PatchCore memory bank, and frozen thresholds ready for immediate use.
