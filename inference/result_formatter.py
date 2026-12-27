"""Structured response formatter for Python and FastAPI callers."""

from __future__ import annotations

import base64
from pathlib import Path


SCORE_INTERPRETATION_NOTE = (
    "YOLO confidence scores and PatchCore anomaly distances are distinct, uncalibrated "
    "quantities and are NEVER combined into a probability. Zero detections do not guarantee "
    "a defect-free surface, and PatchCore image scores can be elevated by frame edges or fixtures."
)


def file_to_data_uri(path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def format_prediction_response(
    *,
    filename: str,
    width: int,
    height: int,
    model_version: str,
    yolo_result: dict | None,
    patchcore_result: dict | None,
    visualizations: dict[str, str | None],
    processing_time_ms: float,
    include_base64: bool = False,
) -> dict:
    payload: dict = {
        "success": True,
        "status": "success",
        "filename": filename,
        "image_name": filename,
        "image_resolution_wh": [width, height],
        "model_version": model_version,
        "yolo": yolo_result,
        "patchcore": patchcore_result,
        "visualizations": visualizations,
        "processing_time_ms": round(processing_time_ms, 2),
        "error": None,
        "score_interpretation_note": SCORE_INTERPRETATION_NOTE,
    }
    if include_base64:
        payload["visualizations_base64"] = {
            k: file_to_data_uri(v) for k, v in visualizations.items()
        }
    return payload
