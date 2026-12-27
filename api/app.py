"""FastAPI REST Backend — Industrial Rubber Defect Detection (YOLO11s + PatchCore).

Launch:
    uvicorn api.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from inference.dinov2_inference import DINOv2Inference
from inference.predictor import DEFAULT_CONFIG_PATH, PROJECT_ROOT, RubberDefectPredictor
from inference.preprocessing import decode_image_bytes

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Industrial Rubber Defect Detection API",
    description=(
        "Production-ready inference API serving pre-trained YOLO11s object detection, "
        "Anomalib PatchCore anomaly detection/heatmaps, and frozen DINOv2 visual similarity retrieval. "
        "No training required."
    ),
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve generated visualization images so remote frontends can fetch them directly via HTTP.
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")

_predictor: Optional[RubberDefectPredictor] = None
_dinov2: Optional[DINOv2Inference] = None


def get_predictor(need_yolo: bool = True, need_pc: bool = True) -> RubberDefectPredictor:
    global _predictor
    if _predictor is None:
        _predictor = RubberDefectPredictor(
            config_path=DEFAULT_CONFIG_PATH,
            load_yolo=need_yolo,
            load_patchcore=need_pc,
            output_dir=OUTPUTS_DIR,
        )
    else:
        if need_yolo:
            _predictor.ensure_yolo_loaded()
        if need_pc:
            _predictor.ensure_patchcore_loaded()
    return _predictor


def get_dinov2() -> DINOv2Inference:
    global _dinov2
    if _dinov2 is None:
        import yaml

        cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        dc = cfg["dinov2"]
        _dinov2 = DINOv2Inference(
            model_dir=PROJECT_ROOT / dc["model_dir"],
            model_id=str(dc["model_id"]),
            device=str(cfg.get("device", "auto")),
            whole_image_size=int(dc.get("whole_image_size", 518)),
            crop_image_size=int(dc.get("crop_image_size", 224)),
            crop_pad_factor=float(dc.get("crop_pad_factor", 1.8)),
            crop_min_side_px=int(dc.get("crop_min_side_px", 48)),
        )
    return _dinov2


def _attach_output_urls(result: dict) -> dict:
    urls: dict[str, str | None] = {}
    for k, v in (result.get("visualizations") or {}).items():
        if v:
            p = Path(v)
            try:
                rel = p.resolve().relative_to(OUTPUTS_DIR.resolve())
                urls[k] = f"/outputs/{rel.as_posix()}"
            except ValueError:
                urls[k] = None
        else:
            urls[k] = None
    result["visualization_urls"] = urls
    return result


class HealthResponse(BaseModel):
    status: str
    model_version: str
    yolo_loaded: bool
    patchcore_loaded: bool
    dinov2_loaded: bool
    yolo_checkpoint_exists: bool
    patchcore_checkpoint_exists: bool
    dinov2_artifacts_exist: bool
    available_components: list[str]
    device_yolo: Optional[str] = None
    device_patchcore: Optional[str] = None
    device_dinov2: Optional[str] = None


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    import yaml

    cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    yolo_ckpt = PROJECT_ROOT / cfg["yolo"]["weights_path"]
    pc_ckpt = PROJECT_ROOT / cfg["patchcore"]["weights_path"]
    dino_dir = PROJECT_ROOT / cfg["dinov2"]["model_dir"]
    dino_ok = all(
        (dino_dir / fn).exists()
        for fn in (
            "defect_crop_cls.npy",
            "defect_index_metadata.csv",
            "whole_image_cls.npy",
            "whole_image_index_metadata.csv",
        )
    )

    components = []
    if yolo_ckpt.exists():
        components.append("yolo11s")
    if pc_ckpt.exists():
        components.append("patchcore")
    if dino_ok:
        components.append("dinov2")

    return HealthResponse(
        status="ok",
        model_version=str(cfg["model_version"]),
        yolo_loaded=bool(_predictor and _predictor.yolo is not None),
        patchcore_loaded=bool(_predictor and _predictor.patchcore is not None),
        dinov2_loaded=bool(_dinov2 is not None),
        yolo_checkpoint_exists=yolo_ckpt.exists(),
        patchcore_checkpoint_exists=pc_ckpt.exists(),
        dinov2_artifacts_exist=dino_ok,
        available_components=components,
        device_yolo=_predictor.yolo.device if (_predictor and _predictor.yolo) else None,
        device_patchcore=_predictor.patchcore.device_str if (_predictor and _predictor.patchcore) else None,
        device_dinov2=_dinov2.device_str if _dinov2 else None,
    )


@app.post("/predict")
async def predict_unified(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.01, le=0.99, description="YOLO11s confidence threshold"),
    iou: float = Query(0.50, ge=0.10, le=0.95, description="YOLO11s NMS IoU threshold"),
    full_frame_roi: bool = Query(
        False, description="Use full image ROI for PatchCore instead of IRuDD crop"
    ),
    include_base64: bool = Query(
        False, description="Include base64 data URIs for generated visualization images"
    ),
):
    try:
        data = await file.read()
        pred = get_predictor(need_yolo=True, need_pc=True)
        res = pred.predict(
            data,
            filename=file.filename or "upload.jpg",
            mode="both",
            conf=conf,
            iou=iou,
            full_frame_roi=full_frame_roi,
            include_base64=include_base64,
        )
        return _attach_output_urls(res)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc


@app.post("/predict/yolo")
async def predict_yolo_only(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.01, le=0.99),
    iou: float = Query(0.50, ge=0.10, le=0.95),
    include_base64: bool = Query(False),
):
    try:
        data = await file.read()
        pred = get_predictor(need_yolo=True, need_pc=False)
        res = pred.predict(
            data,
            filename=file.filename or "upload.jpg",
            mode="yolo",
            conf=conf,
            iou=iou,
            include_base64=include_base64,
        )
        return _attach_output_urls(res)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"YOLO inference error: {exc}") from exc


@app.post("/predict/patchcore")
async def predict_patchcore_only(
    file: UploadFile = File(...),
    full_frame_roi: bool = Query(False),
    include_base64: bool = Query(False),
):
    try:
        data = await file.read()
        pred = get_predictor(need_yolo=False, need_pc=True)
        res = pred.predict(
            data,
            filename=file.filename or "upload.jpg",
            mode="patchcore",
            full_frame_roi=full_frame_roi,
            include_base64=include_base64,
        )
        return _attach_output_urls(res)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PatchCore inference error: {exc}") from exc


@app.post("/predict/dinov2")
async def predict_dinov2(
    file: UploadFile = File(...),
    mode: str = Query(
        "whole_image",
        pattern="^(whole_image|crop)$",
        description="Use 'crop' to query the 1,134-defect index (best for defect regions) or 'whole_image' for the 603-frame index.",
    ),
    top_k: int = Query(5, ge=1, le=20, description="Number of nearest historical IRuDD matches to return"),
    crop_box: Optional[str] = Query(
        None,
        description="Optional bounding box 'x1,y1,x2,y2' in pixels (used when mode='crop')",
    ),
    include_embedding: bool = Query(
        False,
        description="Include the full L2-normalized 768-dim float embedding vector in the JSON response",
    ),
):
    try:
        data = await file.read()
        img_bgr = decode_image_bytes(data, file.filename or "upload.jpg")
        parsed_box = None
        if crop_box is not None and crop_box.strip():
            parts = [float(p.strip()) for p in crop_box.split(",")]
            if len(parts) != 4:
                raise ValueError("crop_box must contain exactly 4 comma-separated numbers: 'x1,y1,x2,y2'.")
            parsed_box = (parts[0], parts[1], parts[2], parts[3])
            mode = "crop"

        dino = get_dinov2()
        res = dino.predict(
            img_bgr,
            mode=mode,
            top_k=top_k,
            crop_box=parsed_box,
            include_embedding=include_embedding,
        )
        return {
            "success": True,
            "status": "success",
            "filename": file.filename or "upload.jpg",
            "image_resolution_wh": [int(img_bgr.shape[1]), int(img_bgr.shape[0])],
            "dinov2": res,
            "error": None,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"DINOv2 inference error: {exc}") from exc


@app.post("/predict/batch")
async def predict_batch(
    files: list[UploadFile] = File(...),
    mode: str = Query("both", pattern="^(both|yolo|patchcore)$"),
    conf: float = Query(0.25, ge=0.01, le=0.99),
    iou: float = Query(0.50, ge=0.10, le=0.95),
    full_frame_roi: bool = Query(False),
    include_base64: bool = Query(False),
):
    if not files:
        raise HTTPException(status_code=400, detail="At least one image file is required.")
    if len(files) > 20:
        raise HTTPException(status_code=400, detail="Maximum 20 images per batch request.")
    try:
        pred = get_predictor(
            need_yolo=mode in ("both", "yolo"),
            need_pc=mode in ("both", "patchcore"),
        )
        results = []
        for f in files:
            data = await f.read()
            try:
                res = pred.predict(
                    data,
                    filename=f.filename or "upload.jpg",
                    mode=mode,
                    conf=conf,
                    iou=iou,
                    full_frame_roi=full_frame_roi,
                    include_base64=include_base64,
                )
                results.append(_attach_output_urls(res))
            except ValueError as exc:
                results.append(
                    {
                        "success": False,
                        "status": "error",
                        "filename": f.filename or "upload.jpg",
                        "error": str(exc),
                    }
                )
        return {
            "success": True,
            "count": len(results),
            "model_version": pred.model_version,
            "results": results,
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Batch inference error: {exc}") from exc
