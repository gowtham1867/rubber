"""Reusable singleton-style unified predictor for YOLO11s + PatchCore rubber defect inspection.

Example:
    from inference.predictor import RubberDefectPredictor

    predictor = RubberDefectPredictor()
    result = predictor.predict("examples/input/external_sample.jpg")
    print(result)
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from .patchcore_inference import PatchCoreInference
from .postprocessing import compose_quad_panel, draw_yolo_boxes, render_anomaly_heatmap
from .preprocessing import load_image_input
from .result_formatter import format_prediction_response
from .yolo_inference import YOLOInference

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "inference_config.yaml"


def _resolve_path(path_value: str | Path) -> Path:
    p = Path(path_value)
    return p if p.is_absolute() else PROJECT_ROOT / p


class RubberDefectPredictor:
    """Loads existing trained YOLO11s and/or PatchCore models once and reuses them for all predictions."""

    def __init__(
        self,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
        device: str | None = None,
        load_yolo: bool = True,
        load_patchcore: bool = True,
        output_dir: str | Path | None = None,
    ) -> None:
        cfg_p = Path(config_path)
        if not cfg_p.exists():
            raise FileNotFoundError(f"Inference configuration not found: {cfg_p}")
        self.config: dict = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
        self.model_version: str = str(self.config["model_version"])
        self.device_setting: str = device or str(self.config.get("device", "auto"))

        prep_cfg = self.config.get("preprocessing", {})
        self.min_dim = int(prep_cfg.get("min_image_dim", 64))
        self.max_dim = int(prep_cfg.get("max_image_dim", 8000))

        out_cfg = self.config.get("outputs", {})
        self.output_dir = _resolve_path(output_dir or out_cfg.get("directory", "outputs"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.heatmap_alpha = float(out_cfg.get("heatmap_alpha", 0.45))

        yolo_cfg = self.config["yolo"]
        pc_cfg = self.config["patchcore"]
        self.yolo_weights_path = _resolve_path(yolo_cfg["weights_path"])
        self.patchcore_weights_path = _resolve_path(pc_cfg["weights_path"])
        self.patchcore_thresholds_path = _resolve_path(pc_cfg["thresholds_path"])
        self.default_full_frame_roi = bool(pc_cfg.get("default_full_frame_roi", False))

        self.yolo: YOLOInference | None = None
        self.patchcore: PatchCoreInference | None = None

        if load_yolo:
            self.ensure_yolo_loaded()
        if load_patchcore:
            self.ensure_patchcore_loaded()

    def ensure_yolo_loaded(self) -> YOLOInference:
        if self.yolo is None:
            yolo_cfg = self.config["yolo"]
            self.yolo = YOLOInference(
                weights_path=self.yolo_weights_path,
                device=self.device_setting,
                imgsz=int(yolo_cfg.get("imgsz", 960)),
                conf_threshold=float(yolo_cfg.get("conf_threshold", 0.25)),
                iou_threshold=float(yolo_cfg.get("iou_threshold", 0.50)),
            )
        return self.yolo

    def ensure_patchcore_loaded(self) -> PatchCoreInference:
        if self.patchcore is None:
            self.patchcore = PatchCoreInference(
                weights_path=self.patchcore_weights_path,
                thresholds_path=self.patchcore_thresholds_path,
                device=self.device_setting,
            )
        return self.patchcore

    def predict(
        self,
        image: str | Path | np.ndarray | bytes,
        filename: str | None = None,
        mode: str = "both",
        conf: float | None = None,
        iou: float | None = None,
        full_frame_roi: bool | None = None,
        save_visuals: bool = True,
        include_base64: bool = False,
        output_dir: str | Path | None = None,
    ) -> dict:
        if mode not in ("both", "yolo", "patchcore"):
            raise ValueError(f"Invalid mode '{mode}'. Expected 'both', 'yolo', or 'patchcore'.")

        img_bgr, image_name = load_image_input(
            image,
            filename=filename,
            min_dim=self.min_dim,
            max_dim=self.max_dim,
        )
        h, w = img_bgr.shape[:2]
        t_total = time.perf_counter()

        out_root = Path(output_dir) if output_dir else self.output_dir
        if save_visuals:
            out_root.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        safe_stem = "".join(c if (c.isalnum() or c in "-_") else "_" for c in Path(image_name).stem)[:40] or "image"
        prefix = out_root / f"{safe_stem}_{ts}"

        yolo_res = None
        yolo_vis = None
        if mode in ("both", "yolo"):
            yolo_model = self.ensure_yolo_loaded()
            yolo_res = yolo_model.predict(img_bgr, conf=conf, iou=iou)
            if save_visuals:
                yolo_vis = draw_yolo_boxes(img_bgr, yolo_res["detections"])

        pc_res = None
        heat_vis = None
        overlay_vis = None
        if mode in ("both", "patchcore"):
            pc_model = self.ensure_patchcore_loaded()
            use_ff = self.default_full_frame_roi if full_frame_roi is None else bool(full_frame_roi)
            pc_res, full_map, roi_box = pc_model.predict(img_bgr, use_full_frame_roi=use_ff)
            if save_visuals:
                heat_vis, overlay_vis = render_anomaly_heatmap(
                    img_bgr,
                    full_map,
                    roi_box,
                    float(pc_model.thresholds["heatmap_vmin"]),
                    float(pc_model.thresholds["heatmap_vmax"]),
                    threshold=float(pc_model.thresholds["pixel_threshold_frozen"]),
                    alpha=self.heatmap_alpha,
                )

        vis_paths: dict[str, str | None] = {
            "original": None,
            "yolo_annotated": None,
            "anomaly_heatmap": None,
            "overlay": None,
            "combined": None,
        }
        if save_visuals:
            orig_p = Path(f"{prefix}_original.jpg")
            cv2.imwrite(str(orig_p), img_bgr)
            vis_paths["original"] = str(orig_p)
            if yolo_vis is not None:
                yp = Path(f"{prefix}_yolo.jpg")
                cv2.imwrite(str(yp), yolo_vis)
                vis_paths["yolo_annotated"] = str(yp)
            if heat_vis is not None and overlay_vis is not None and pc_res is not None:
                hp = Path(f"{prefix}_heatmap.jpg")
                op = Path(f"{prefix}_overlay.jpg")
                cv2.imwrite(str(hp), heat_vis)
                cv2.imwrite(str(op), overlay_vis)
                vis_paths["anomaly_heatmap"] = str(hp)
                vis_paths["overlay"] = str(op)
                pc_res["heatmap_path"] = str(hp)
            if yolo_vis is not None and heat_vis is not None and overlay_vis is not None:
                cp = Path(f"{prefix}_combined.jpg")
                cv2.imwrite(str(cp), compose_quad_panel(img_bgr, yolo_vis, heat_vis, overlay_vis))
                vis_paths["combined"] = str(cp)

        total_ms = (time.perf_counter() - t_total) * 1000.0
        return format_prediction_response(
            filename=image_name,
            width=w,
            height=h,
            model_version=self.model_version,
            yolo_result=yolo_res,
            patchcore_result=pc_res,
            visualizations=vis_paths,
            processing_time_ms=total_ms,
            include_base64=include_base64,
        )
