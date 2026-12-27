"""Independent inference wrapper for the trained YOLO11s defect detector."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch


def select_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


class YOLOInference:
    """Loads the existing YOLO11s checkpoint once and executes inference only (no training)."""

    def __init__(
        self,
        weights_path: str | Path,
        device: str = "auto",
        imgsz: int = 960,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.50,
    ) -> None:
        from ultralytics import YOLO

        wp = Path(weights_path)
        if not wp.exists():
            raise FileNotFoundError(
                f"YOLO checkpoint not found at '{wp}'. "
                "Verify models/yolo/best.pt exists (run: python scripts/verify_model.py)."
            )
        self.weights_path = wp
        self.device = select_device(device)
        self.imgsz = int(imgsz)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.model = YOLO(str(wp))

    def predict(
        self,
        img_bgr: np.ndarray,
        conf: float | None = None,
        iou: float | None = None,
    ) -> dict:
        c_thr = self.conf_threshold if conf is None else float(conf)
        i_thr = self.iou_threshold if iou is None else float(iou)
        dev_arg = 0 if self.device == "cuda" else "cpu"
        h, w = img_bgr.shape[:2]

        t0 = time.perf_counter()
        res = self.model.predict(
            source=img_bgr,
            imgsz=self.imgsz,
            conf=c_thr,
            iou=i_thr,
            device=dev_arg,
            verbose=False,
        )[0]
        ms = (time.perf_counter() - t0) * 1000.0

        detections: list[dict] = []
        if res.boxes is not None and len(res.boxes) > 0:
            confs = res.boxes.conf.cpu().numpy()
            xyxys = res.boxes.xyxy.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy()
            for rank, oi in enumerate(np.argsort(-confs), start=1):
                x1, y1, x2, y2 = [float(v) for v in xyxys[oi]]
                bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
                detections.append(
                    {
                        "index": rank,
                        "class_id": int(clss[oi]),
                        "class_name": str(res.names.get(int(clss[oi]), "defect")),
                        "confidence": round(float(confs[oi]), 4),
                        "xyxy_px": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        "xywh_norm": [
                            round(((x1 + x2) / 2.0) / w, 4),
                            round(((y1 + y2) / 2.0) / h, 4),
                            round(bw / w, 4),
                            round(bh / h, 4),
                        ],
                    }
                )

        return {
            "detection_count": len(detections),
            "detections": detections,
            "conf_threshold": c_thr,
            "iou_threshold": i_thr,
            "imgsz": self.imgsz,
            "device": self.device,
            "inference_ms": round(ms, 2),
        }
