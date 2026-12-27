"""Independent inference wrapper for the saved Anomalib PatchCore memory bank."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from .preprocessing import compute_roi_box
from .yolo_inference import select_device


class PatchCoreInference:
    """Loads the saved PatchCore memory bank directly and runs inference only (never rebuilds bank)."""

    def __init__(
        self,
        weights_path: str | Path,
        thresholds_path: str | Path,
        device: str = "auto",
    ) -> None:
        from anomalib.models.image.patchcore.torch_model import PatchcoreModel

        wp = Path(weights_path)
        if not wp.exists():
            raise FileNotFoundError(
                f"PatchCore memory bank not found at '{wp}'. "
                "Verify models/patchcore/patchcore_irudd_bank.pt exists "
                "(run: python scripts/verify_model.py)."
            )
        tp = Path(thresholds_path)
        if not tp.exists():
            raise FileNotFoundError(
                f"PatchCore frozen thresholds file not found at '{tp}'. "
                "Verify models/patchcore/frozen_thresholds.json exists."
            )

        self.weights_path = wp
        self.thresholds_path = tp
        self.device_str = select_device(device)
        self.device = torch.device(self.device_str)

        payload = torch.load(wp, map_location="cpu", weights_only=False)
        self.preprocessing: dict = dict(payload["preprocessing"])
        self.thresholds: dict = json.loads(tp.read_text(encoding="utf-8"))
        self.backbone_name: str = str(payload["backbone"])
        self.layers: tuple[str, ...] = tuple(payload["layers"])
        self.num_neighbors: int = int(payload["num_neighbors"])
        self.memory_bank_shape: list[int] = list(payload["memory_bank"].shape)

        # Uses the saved ImageNet pretrained backbone configuration + saved IRuDD memory bank.
        # No memory bank recomputation or training occurs here.
        self.model = PatchcoreModel(
            layers=self.layers,
            backbone=self.backbone_name,
            pre_trained=bool(payload.get("pre_trained", True)),
            num_neighbors=self.num_neighbors,
        ).to(self.device)
        self.model.memory_bank = payload["memory_bank"].to(self.device, dtype=torch.float32)
        self.model.eval()

        rw = int(self.preprocessing["roi_infer_width"])
        rh = int(self.preprocessing["roi_infer_height"])
        self._transform = transforms.Compose(
            [
                transforms.Resize((rh, rw), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=self.preprocessing["mean"],
                    std=self.preprocessing["std"],
                ),
            ]
        )

    def predict(
        self,
        img_bgr: np.ndarray,
        use_full_frame_roi: bool = False,
    ) -> tuple[dict, np.ndarray, tuple[int, int, int, int]]:
        h, w = img_bgr.shape[:2]
        if use_full_frame_roi:
            rx0, ry0, rx1, ry1 = 0, 0, w, h
        else:
            rx0, ry0, rx1, ry1 = compute_roi_box(
                w,
                h,
                float(self.preprocessing["roi_x0_norm"]),
                float(self.preprocessing["roi_x1_norm"]),
                float(self.preprocessing["roi_y0_norm"]),
                float(self.preprocessing["roi_y1_norm"]),
            )

        roi_rgb = cv2.cvtColor(img_bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2RGB)
        inp = self._transform(Image.fromarray(roi_rgb)).unsqueeze(0).to(self.device)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model(inp)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0

        amap_roi = out.anomaly_map.squeeze().detach().cpu().numpy().astype(np.float32)
        img_score = float(out.pred_score.squeeze().detach().cpu().item())

        amap_full = np.zeros((h, w), dtype=np.float32)
        amap_full[ry0:ry1, rx0:rx1] = cv2.resize(
            amap_roi, (rx1 - rx0, ry1 - ry0), interpolation=cv2.INTER_LINEAR
        )

        img_thr = float(self.thresholds["image_threshold_frozen"])
        pix_thr = float(self.thresholds["pixel_threshold_frozen"])
        roi_vals = amap_full[ry0:ry1, rx0:rx1]
        pct_above = float((roi_vals >= pix_thr).mean() * 100.0)

        result = {
            "anomaly_score": round(img_score, 4),
            "image_threshold": round(img_thr, 4),
            "pixel_threshold": round(pix_thr, 4),
            "anomaly_detected": bool(img_score >= img_thr),
            "pct_roi_pixels_above_pixel_threshold": round(pct_above, 2),
            "roi_box_xyxy": [rx0, ry0, rx1, ry1],
            "full_frame_roi": bool(use_full_frame_roi),
            "device": self.device_str,
            "inference_ms": round(ms, 2),
            "heatmap_path": None,
        }
        return result, amap_full, (rx0, ry0, rx1, ry1)
