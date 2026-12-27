# DINOv2 Frontend Integration Guide

> **Model status:** `facebook/dinov2-base` (Meta AI ViT-B/14, **`768`-d**, `patch_size=14`) — **frozen pretrained feature extractor** (NOT trained from scratch, NOT fine-tuned, NOT an object detector).

---

## 1. What DINOv2 Does in This Project

DINOv2 extracts an L2-normalized `768`-dimensional visual embedding from an uploaded rubber image (or a cropped defect box) and searches the saved Phase 4 **IRuDD reference embedding database** using cosine similarity:

- **`mode=crop` (recommended):** Resizes a cropped defect region (`224×224`, padded `1.8×` when `crop_box` is supplied, min `48 px`) and retrieves the top-K most visually similar defects from **`1,134`** historical IRuDD test-split defect crops (`models/dinov2/defect_crop_cls.npy`). Also returns an unsupervised visual cluster majority vote (`0–3`).
- **`mode=whole_image` (default):** Resizes the full image to `518×518` and retrieves the top-K closest frames from **`603`** historical IRuDD frames (`models/dinov2/whole_image_cls.npy`). *(Note: static camera fixtures heavily dominate whole-image similarity on IRuDD frames.)*

---

## 2. Starting the Backend

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

- **First-run internet requirement:** On the very first `POST /predict/dinov2` request, Hugging Face `transformers` automatically downloads and caches the generic pretrained `facebook/dinov2-base` backbone (`~330 MB`). Subsequent requests run completely offline and reuse the loaded model in memory (`~22–29 ms` GPU, `~134 ms` CPU).
- Check readiness at `GET /health` → look for `"dinov2"` in `available_components` and `dinov2_artifacts_exist: true`.

---

## 3. Endpoint & Query Parameters

**`POST /predict/dinov2`**  
Content-Type: `multipart/form-data` with field `file` (valid JPEG, PNG, BMP, TIFF, or WebP, `64×64` to `8000×8000` px).

| Query Param | Default | Description |
|---|---|---|
| `mode` | `"whole_image"` | `"crop"` (defect similarity against 1,134 defects) or `"whole_image"` (frame similarity against 603 frames) |
| `top_k` | `5` | Number of nearest historical neighbors to return (`1–20`) |
| `crop_box` | `null` | Optional pixel bounding box `"x1,y1,x2,y2"` (e.g., from YOLO11s output). Automatically forces `mode="crop"`. |
| `include_embedding` | `false` | Set `true` to return the full `768`-element float vector in `dinov2.embedding` |

### `curl` & JavaScript `fetch()` Examples

```bash
curl -X POST "http://localhost:8000/predict/dinov2?mode=crop&top_k=5&crop_box=292.0,205.4,320.0,231.2" \
  -F "file=@examples/input/external_sample.jpg"
```

```javascript
async function queryDINOv2(file, yoloBox = null) {
  const formData = new FormData();
  formData.append("file", file);

  const params = new URLSearchParams({ top_k: "5" });
  if (yoloBox) {
    // yoloBox = [x1, y1, x2, y2] from /predict/yolo
    params.set("mode", "crop");
    params.set("crop_box", yoloBox.join(","));
  } else {
    params.set("mode", "whole_image");
  }

  const res = await fetch(`http://localhost:8000/predict/dinov2?${params}`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || `Request failed (${res.status})`);
  }
  return res.json();
}
```

---

## 4. Actual JSON Response Example (`POST /predict/dinov2?mode=crop&top_k=5&crop_box=292.0,205.4,320.0,231.2`)

*(Recorded directly from `examples/output/dinov2_crop_sample_response.json`.)*

```json
{
  "success": true,
  "status": "success",
  "filename": "external_sample.jpg",
  "image_resolution_wh": [1011, 638],
  "dinov2": {
    "model_id": "facebook/dinov2-base",
    "model_type": "frozen_pretrained_feature_extractor",
    "fine_tuned": false,
    "mode": "crop",
    "input_size": 224,
    "applied_crop_xyxy": [281, 193, 331, 244],
    "embedding_dim": 768,
    "patch_size": 14,
    "l2_norm": 1.0,
    "is_finite": true,
    "reference_index": "defect_crop_cls",
    "reference_index_size": 1134,
    "top_k": 5,
    "max_cosine_similarity": 0.3811,
    "nearest_neighbors": [
      {
        "rank": 1,
        "cosine_similarity": 0.3811,
        "defect_idx": 416,
        "image_id": 5255,
        "stem": "5255",
        "group_id": 27,
        "size_cat": "small",
        "bw_px": 14.5,
        "bh_px": 16.6,
        "area_px": 241.6,
        "unsupervised_visual_cluster_id": 1
      }
    ],
    "nearest_visual_cluster": {
      "unsupervised_visual_cluster_id": 0,
      "vote_count": 4,
      "top_k": 5,
      "vote_share": 0.8,
      "note": "Majority vote among top-K nearest IRuDD defect crops (unsupervised K-means k=4). NOT a verified defect class or label."
    },
    "device": "cuda",
    "inference_ms": 28.61,
    "embedding_preview": [0.006684, -0.063909, 0.041557, -0.014422, 0.001532, -0.02554, 0.051858, -0.031764],
    "limitations_note": "DINOv2 (facebook/dinov2-base) is deployed as a FROZEN pretrained feature extractor..."
  },
  "error": null
}
```

---

## 5. Error Responses

| HTTP Status | Example Cause | Response Body |
|---|---|---|
| `400` | Invalid image bytes / unsupported dimensions | `{"detail": "Could not decode image 'bad.jpg'..."}` |
| `400` | Malformed `crop_box` (not 4 numbers) | `{"detail": "crop_box must contain exactly 4 comma-separated numbers: 'x1,y1,x2,y2'."}` |
| `422` | Missing `file` field or `top_k` outside `1–20` | FastAPI validation error JSON |
| `503` | Missing `models/dinov2/*.npy` or metadata CSV | `{"detail": "Missing required DINOv2 reference artifact(s)..."}` |

---

## 6. How to Display Results in the UI

- Label the panel clearly as **"Similar Historical Defects (DINOv2 — Frozen Representation)"**, separate from YOLO bounding boxes and PatchCore anomaly heatmaps.
- Show `max_cosine_similarity` as a **cosine similarity score** (range `-1` to `1`), **never** as a defect probability.
- Show `nearest_neighbors` in a compact table (`rank`, `image_id`, `group_id`, `size_cat`, `bw_px × bh_px`, `cosine_similarity`).
- If displaying `nearest_visual_cluster`, explicitly caption it **"Visual Cluster (unsupervised, not a defect class)"**.
- For out-of-distribution sheets (like dark non-IRuDD rubber sheets), low similarity (`~0.24–0.38`) is expected and honest!
