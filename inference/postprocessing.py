"""Postprocessing and visualization rendering utilities (YOLO boxes, PatchCore heatmaps, quad panel)."""

from __future__ import annotations

import cv2
import numpy as np


def draw_yolo_boxes(img_bgr: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Draw YOLO11s bounding boxes and confidence labels on a copy of the image."""
    vis = img_bgr.copy()
    h, w = vis.shape[:2]
    thickness = max(2, int(round(max(h, w) / 480.0)))
    scale = max(0.5, min(1.0, max(h, w) / 1400.0))

    if not detections:
        cv2.putText(
            vis, "YOLO11s: 0 defects flagged", (16, 36),
            cv2.FONT_HERSHEY_SIMPLEX, scale * 1.1, (0, 0, 0), thickness + 3, cv2.LINE_AA,
        )
        cv2.putText(
            vis, "YOLO11s: 0 defects flagged", (16, 36),
            cv2.FONT_HERSHEY_SIMPLEX, scale * 1.1, (0, 220, 255), thickness, cv2.LINE_AA,
        )
        return vis

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["xyxy_px"]]
        label = f"{det['class_name']} {det['confidence']:.2f}"
        color = (0, 60, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 0), thickness + 2)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
        (tw, th), bl = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.8, max(1, thickness - 1)
        )
        lx = max(0, min(w - tw - 6, x1))
        ly = y1 - th - bl - 6
        if ly >= 0:
            cv2.rectangle(vis, (lx, ly), (lx + tw + 6, y1), color, -1)
            cv2.putText(
                vis, label, (lx + 3, y1 - bl - 3),
                cv2.FONT_HERSHEY_SIMPLEX, scale * 0.8, (255, 255, 255), max(1, thickness - 1), cv2.LINE_AA,
            )
        else:
            cv2.rectangle(vis, (lx, y2), (lx + tw + 6, min(h - 1, y2 + th + bl + 6)), color, -1)
            cv2.putText(
                vis, label, (lx + 3, min(h - 4, y2 + th + 3)),
                cv2.FONT_HERSHEY_SIMPLEX, scale * 0.8, (255, 255, 255), max(1, thickness - 1), cv2.LINE_AA,
            )
    return vis


def render_anomaly_heatmap(
    img_bgr: np.ndarray,
    full_map: np.ndarray,
    roi_box: tuple[int, int, int, int],
    vmin: float,
    vmax: float,
    threshold: float | None = None,
    alpha: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (heatmap_bgr, overlay_bgr) aligned strictly to original image coordinates."""
    rx0, ry0, rx1, ry1 = roi_box
    norm = np.clip((full_map - vmin) / max(1e-6, (vmax - vmin)), 0.0, 1.0)
    heat_bgr = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_JET)

    masked_heat = np.zeros_like(heat_bgr)
    masked_heat[ry0:ry1, rx0:rx1] = heat_bgr[ry0:ry1, rx0:rx1]

    overlay = img_bgr.copy()
    overlay[ry0:ry1, rx0:rx1] = cv2.addWeighted(
        img_bgr[ry0:ry1, rx0:rx1], 1.0 - alpha, heat_bgr[ry0:ry1, rx0:rx1], alpha, 0
    )
    cv2.rectangle(overlay, (rx0, ry0), (rx1 - 1, ry1 - 1), (0, 255, 0), 1)
    if threshold is not None:
        mask = np.zeros(full_map.shape, dtype=np.uint8)
        mask[ry0:ry1, rx0:rx1] = (full_map[ry0:ry1, rx0:rx1] >= threshold).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cnts, -1, (0, 255, 255), 2)
    return masked_heat, overlay


def compose_quad_panel(
    orig_bgr: np.ndarray,
    yolo_bgr: np.ndarray,
    heat_bgr: np.ndarray,
    overlay_bgr: np.ndarray,
) -> np.ndarray:
    """Create a 2x2 inspection panel (Original | YOLO11s | PatchCore Heatmap | Overlay)."""
    h, w = orig_bgr.shape[:2]
    tw, th = min(640, w), int(round(min(640, w) * (h / max(1, w))))

    def _tile(img: np.ndarray, title: str) -> np.ndarray:
        t = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, 0), (tw, 30), (20, 20, 20), -1)
        cv2.putText(t, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        return t

    top = np.hstack([_tile(orig_bgr, "1. Original Input"), _tile(yolo_bgr, "2. YOLO11s Detections")])
    bot = np.hstack([_tile(heat_bgr, "3. PatchCore Anomaly Map"), _tile(overlay_bgr, "4. Anomaly Overlay")])
    return np.vstack([top, bot])
