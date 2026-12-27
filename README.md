# Industrial Rubber Defect Detection — Deployed Inference Package

Production-ready inference backend for **Industrial Rubber Defect Detection** using two complementary pre-trained models trained on the **IRuDD** dataset (ICECCME 2026) with leak-free group-aware splits:

1. **YOLO11s (`yolo11s_960_strided4`)** — Supervised defect bounding-box detector (`defect` class, `imgsz=960`).
2. **Anomalib PatchCore (`Wide ResNet-50-2`)** — Anomaly distance scoring and pixel-aligned heatmap localization backed by a saved `[10,976, 1,536]` memory bank.

> **No training required.** Every required trained weight, memory bank, frozen threshold, config, and inference script is included directly in this repository.  
> For step-by-step installation and frontend integration, start with **[SETUP_GUIDE.md](SETUP_GUIDE.md)** and **[FRONTEND_INTEGRATION.md](FRONTEND_INTEGRATION.md)**.

---

## Quick Start

```bash
git clone https://github.com/gowtham1867/rubber.git
cd rubber
python -m venv venv
# Windows: venv\Scripts\activate  |  Linux/macOS: source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# 1. Verify model files & SHA-256 checksums
python scripts/verify_model.py

# 2. Run a prediction on a bundled sample image
python scripts/run_inference.py --image examples/input/external_sample.jpg --full-frame-roi

# 3. Start the FastAPI server for frontend integration
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Interactive API docs are automatically available at `http://localhost:8000/docs`.

---

## Deployed Artifacts

| Component | File | Size | SHA-256 |
|---|---|---:|---|
| YOLO11s detector | `models/yolo/best.pt` | `18.32 MB` | `95CC2EADC7B1C7B5FDB4051591D19224DEA8EF30A190D25DF7016F9A7317F926` |
| PatchCore memory bank | `models/patchcore/patchcore_irudd_bank.pt` | `64.31 MB` | `A62D0392581F237AE8D8F282E887E716F36400B415626242D202ACEA1C69C093` |
| Frozen thresholds | `models/patchcore/frozen_thresholds.json` | `<1 KB` | `931FD240C43D62BE22ABFB9057667C63C15A6321C63541C4D09A7B7683D7E876` |

Both `.pt` files are under GitHub's 100 MB single-file hard limit and are committed directly in Git (no `git-lfs` required). On the first PatchCore run, `timm` automatically downloads and caches the generic ImageNet `wide_resnet50_2` backbone weights (`~263 MB`).

---

## Python Interface

```python
from inference.predictor import RubberDefectPredictor

predictor = RubberDefectPredictor()
result = predictor.predict("examples/input/external_sample.jpg", full_frame_roi=True)
print(result["yolo"], result["patchcore"])
```

---

## Verified Benchmark Summary (Untouched IRuDD Test Set, `3,132` Images)

- **YOLO11s (`imgsz=960`, `9,543` boxes):** Precision `0.5184` | Recall `0.4910` | **mAP@50 `0.4629`** | mAP@50-95 `0.1673` | `18.15 ms/img` (`55.1 FPS` RTX 5070).
- **PatchCore (bbox proxy, NOT pixel AUROC):** Inside-box mean `37.9541` vs. outside-ROI `35.4024` (**Cohen's `d = 1.0488`**) | `82.25%` boxes `inside > 24-px ring` | Large defects (`>9,216 px²`): **`28/29` (`96.55%`)** float-area (`28/30 = 93.33%` int) vs. YOLO `0/29`.
- Full report: **[reports/final_research_results.md](reports/final_research_results.md)** | Validation report: **[reports/deployment_validation.md](reports/deployment_validation.md)**.

---

## Key Caveats

- **Separate uncalibrated scores:** YOLO confidence and PatchCore anomaly distance are NOT probabilities and are never combined into a single score.
- **Weakly supervised PatchCore bank:** Trained on 1,400 candidate-normal IRuDD training patches (not verified normal-only data).
- **Fixture sensitivity:** On full IRuDD camera frames, outer static fixtures dominate image-level max scores. Use `full_frame_roi=true` for pre-cropped rubber sheets.
