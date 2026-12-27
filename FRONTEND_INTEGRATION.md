# Frontend Integration Guide — Rubber Defect Detection API

Base URL (local development): **`http://localhost:8000`**  
Interactive docs: **`http://localhost:8000/docs`**  
CORS: Enabled for all origins (`*`) in development.

---

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Check API status, model version, loaded state, and checkpoint availability |
| `POST` | `/predict` | Run **both** YOLO11s + PatchCore on an uploaded image |
| `POST` | `/predict/yolo` | Run **YOLO11s only** (fast bounding boxes) |
| `POST` | `/predict/patchcore` | Run **PatchCore only** (anomaly score + heatmap) |
| `POST` | `/predict/batch` | Upload up to 20 images in one request (`files` field) |
| `GET` | `/outputs/{filename}` | Fetch generated annotated / heatmap / overlay / combined images over HTTP |

### Query Parameters on `/predict`

- `conf` (`float`, default `0.25`, range `0.01–0.99`) — YOLO11s confidence threshold.
- `iou` (`float`, default `0.50`, range `0.10–0.95`) — YOLO11s NMS IoU threshold.
- `full_frame_roi` (`bool`, default `false`) — Set `true` for pre-cropped rubber sheets without IRuDD side camera fixtures.
- `include_base64` (`bool`, default `false`) — Set `true` to embed base64 data URIs (`visualizations_base64`) directly inside the JSON response.

---

## Example Response (`POST /predict?full_frame_roi=true`)

```json
{
  "success": true,
  "status": "success",
  "filename": "external_sample.jpg",
  "image_name": "external_sample.jpg",
  "image_resolution_wh": [1011, 638],
  "model_version": "irudd-yolo11s-patchcore-v1.0.0",
  "yolo": {
    "detection_count": 2,
    "detections": [
      {
        "index": 1,
        "class_id": 0,
        "class_name": "defect",
        "confidence": 0.7912,
        "xyxy_px": [291.9, 205.2, 320.0, 231.2],
        "xywh_norm": [0.3026, 0.342, 0.0278, 0.0407]
      }
    ],
    "conf_threshold": 0.25,
    "iou_threshold": 0.5,
    "imgsz": 960,
    "device": "cuda",
    "inference_ms": 29.8
  },
  "patchcore": {
    "anomaly_score": 71.0408,
    "image_threshold": 64.9385,
    "pixel_threshold": 45.3057,
    "anomaly_detected": true,
    "pct_roi_pixels_above_pixel_threshold": 12.03,
    "roi_box_xyxy": [0, 0, 1011, 638],
    "full_frame_roi": true,
    "device": "cuda",
    "inference_ms": 40.5,
    "heatmap_path": "outputs/external_sample_..._heatmap.jpg"
  },
  "visualizations": {
    "original": "...",
    "yolo_annotated": "...",
    "anomaly_heatmap": "...",
    "overlay": "...",
    "combined": "..."
  },
  "visualization_urls": {
    "original": "/outputs/external_sample_..._original.jpg",
    "yolo_annotated": "/outputs/external_sample_..._yolo.jpg",
    "anomaly_heatmap": "/outputs/external_sample_..._heatmap.jpg",
    "overlay": "/outputs/external_sample_..._overlay.jpg",
    "combined": "/outputs/external_sample_..._combined.jpg"
  },
  "processing_time_ms": 118.24,
  "error": null,
  "score_interpretation_note": "YOLO confidence scores and PatchCore anomaly distances are distinct, uncalibrated quantities and are NEVER combined into a probability..."
}
```

---

## Displaying Outputs in the UI

- **YOLO bounding boxes:** Draw rectangles using `xyxy_px` (`[x1, y1, x2, y2]` in original image pixel coordinates) or `xywh_norm` (`[xc, yc, w, h]` normalized `0–1`).
- **Ready-made images:** Prefix `visualization_urls.*` with `http://localhost:8000` (e.g., `http://localhost:8000/outputs/..._combined.jpg`), or pass `include_base64=true` to use `visualizations_base64.*` directly as `<img src="...">`.
- **Keep scores separate:** Display YOLO `confidence` (detection confidence, `0–1`) and PatchCore `anomaly_score` (feature-space distance vs. `image_threshold=64.9385`) in **separate UI widgets**. Never merge them into one percentage or label them as probabilities.

---

## JavaScript `fetch()` Example

```javascript
async function inspectRubberImage(file) {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(
    "http://localhost:8000/predict?full_frame_roi=true",
    { method: "POST", body: formData }
  );

  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || `Request failed (${res.status})`);
  }

  const data = await res.json();
  console.log("YOLO detections:", data.yolo.detections);
  console.log("PatchCore score:", data.patchcore.anomaly_score);

  const combinedImgUrl = `http://localhost:8000${data.visualization_urls.combined}`;
  return { data, combinedImgUrl };
}
```

---

## Error Responses

| HTTP Status | Cause |
|---|---|
| `400` | Empty file, corrupted image bytes, or unsupported resolution (`<64×64` or `>8000×8000`) |
| `422` | Missing `file` multipart field or out-of-range query parameter |
| `503` | Required model checkpoint or threshold file missing |
| `500` | Unexpected runtime inference error |
