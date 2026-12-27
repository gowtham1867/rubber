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

from inference.predictor import DEFAULT_CONFIG_PATH, PROJECT_ROOT, RubberDefectPredictor

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Industrial Rubber Defect Detection API",
    description=(
        "Production-ready inference API serving pre-trained YOLO11s object detection "
        "and Anomalib PatchCore anomaly detection/heatmaps. No training required."
    ),
    version="1.0.0",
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
    yolo_checkpoint_exists: bool
    patchcore_checkpoint_exists: bool
    available_components: list[str]
    device_yolo: Optional[str] = None
    device_patchcore: Optional[str] = None


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    import yaml

    cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    yolo_ckpt = PROJECT_ROOT / cfg["yolo"]["weights_path"]
    pc_ckpt = PROJECT_ROOT / cfg["patchcore"]["weights_path"]

    components = []
    if yolo_ckpt.exists():
        components.append("yolo11s")
    if pc_ckpt.exists():
        components.append("patchcore")

    return HealthResponse(
        status="ok",
        model_version=str(cfg["model_version"]),
        yolo_loaded=bool(_predictor and _predictor.yolo is not None),
        patchcore_loaded=bool(_predictor and _predictor.patchcore is not None),
        yolo_checkpoint_exists=yolo_ckpt.exists(),
        patchcore_checkpoint_exists=pc_ckpt.exists(),
        available_components=components,
        device_yolo=_predictor.yolo.device if (_predictor and _predictor.yolo) else None,
        device_patchcore=_predictor.patchcore.device_str if (_predictor and _predictor.patchcore) else None,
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
