"""Independent production inference module for frozen DINOv2 feature extraction & similarity retrieval.

Uses the pretrained Meta AI backbone (`facebook/dinov2-base`, ViT-B/14, 768-d, strictly frozen)
together with the saved Phase 4 IRuDD reference embedding indexes (`models/dinov2/`).

IMPORTANT:
- NOT trained from scratch and NOT fine-tuned.
- NOT an object detector or calibrated defect probability classifier.
- Inference-only module: never modifies or updates model weights.
"""

from __future__ import annotations

import csv
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .yolo_inference import select_device

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DINOV2_DIR = PROJECT_ROOT / "models" / "dinov2"

DINOV2_LIMITATIONS_NOTE = (
    "DINOv2 (facebook/dinov2-base) is deployed as a FROZEN pretrained feature extractor "
    "for embedding extraction and cosine-similarity retrieval — NOT fine-tuned, NOT an object "
    "detector, and NOT a calibrated defect probability model. Unsupervised cluster IDs (0-3) "
    "describe visual/contextual groupings (not verified defect classes). Whole-image similarity "
    "can be dominated by background/fixtures (IRuDD mean cos=0.9073); crop mode around a defect "
    "box provides much cleaner pattern similarity."
)


def _load_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class DINOv2Inference:
    """Loads frozen `facebook/dinov2-base` and saved IRuDD reference embeddings once for reuse."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_DINOV2_DIR,
        model_id: str = "facebook/dinov2-base",
        device: str = "auto",
        whole_image_size: int = 518,
        crop_image_size: int = 224,
        crop_pad_factor: float = 1.8,
        crop_min_side_px: int = 48,
    ) -> None:
        from transformers import AutoImageProcessor, AutoModel

        mdir = Path(model_dir)
        defect_emb_p = mdir / "defect_crop_cls.npy"
        defect_meta_p = mdir / "defect_index_metadata.csv"
        whole_emb_p = mdir / "whole_image_cls.npy"
        whole_meta_p = mdir / "whole_image_index_metadata.csv"

        missing = [str(p) for p in (defect_emb_p, defect_meta_p, whole_emb_p, whole_meta_p) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing required DINOv2 reference artifact(s): "
                + ", ".join(missing)
                + ". Run: python scripts/verify_model.py"
            )

        self.model_dir = mdir
        self.model_id = str(model_id)
        self.device_str = select_device(device)
        self.device = torch.device(self.device_str)
        self.whole_image_size = int(whole_image_size)
        self.crop_image_size = int(crop_image_size)
        self.crop_pad_factor = float(crop_pad_factor)
        self.crop_min_side_px = int(crop_min_side_px)

        # Load saved Phase 4 L2-normalized reference embeddings directly (never rebuilt)
        self.defect_embs: np.ndarray = np.load(defect_emb_p).astype(np.float32)
        self.defect_meta: list[dict] = _load_csv_rows(defect_meta_p)
        self.whole_embs: np.ndarray = np.load(whole_emb_p).astype(np.float32)
        self.whole_meta: list[dict] = _load_csv_rows(whole_meta_p)

        if self.defect_embs.shape[0] != len(self.defect_meta):
            raise ValueError(
                f"DINOv2 defect index mismatch: {self.defect_embs.shape[0]} vectors vs {len(self.defect_meta)} rows"
            )
        if self.whole_embs.shape[0] != len(self.whole_meta):
            raise ValueError(
                f"DINOv2 whole-image index mismatch: {self.whole_embs.shape[0]} vectors vs {len(self.whole_meta)} rows"
            )

        # Load frozen pretrained ViT-B/14 backbone (auto-cached by Hugging Face on first run)
        self.processor = AutoImageProcessor.from_pretrained(self.model_id)
        self.model = AutoModel.from_pretrained(self.model_id).to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        self.hidden_dim: int = int(self.model.config.hidden_size)
        self.patch_size: int = int(self.model.config.patch_size)

    def _extract_cls(self, pil_img: Image.Image, target_size: int) -> np.ndarray:
        inputs = self.processor(
            images=[pil_img],
            return_tensors="pt",
            do_resize=True,
            size={"height": target_size, "width": target_size},
            do_center_crop=False,
        )
        pixel_values = inputs["pixel_values"].to(self.device)
        with torch.no_grad():
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda", enabled=True):
                    out = self.model(pixel_values=pixel_values)
            else:
                out = self.model(pixel_values=pixel_values)
            cls_vec = F.normalize(out.last_hidden_state[:, 0, :].float(), dim=-1)
        vec = cls_vec.squeeze(0).detach().cpu().numpy().astype(np.float32)
        if not np.all(np.isfinite(vec)):
            raise RuntimeError("DINOv2 produced non-finite embedding values.")
        return vec

    def _crop_around_box(
        self,
        pil_img: Image.Image,
        crop_box: tuple[float, float, float, float],
    ) -> tuple[Image.Image, list[int]]:
        w, h = pil_img.size
        x1, y1, x2, y2 = crop_box
        x1 = max(0.0, min(float(w - 1), float(x1)))
        y1 = max(0.0, min(float(h - 1), float(y1)))
        x2 = max(x1 + 1.0, min(float(w), float(x2)))
        y2 = max(y1 + 1.0, min(float(h), float(y2)))

        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        bw, bh = x2 - x1, y2 - y1
        side = max(float(self.crop_min_side_px), max(bw, bh) * self.crop_pad_factor)
        cx0 = max(0, int(round(cx - side / 2.0)))
        cy0 = max(0, int(round(cy - side / 2.0)))
        cx1 = min(w, int(round(cx + side / 2.0)))
        cy1 = min(h, int(round(cy + side / 2.0)))
        return pil_img.crop((cx0, cy0, cx1, cy1)), [cx0, cy0, cx1, cy1]

    def _query_defect_index(self, query_vec: np.ndarray, top_k: int) -> tuple[list[dict], dict]:
        sims = self.defect_embs @ query_vec
        k = max(1, min(int(top_k), len(sims)))
        top_idx = np.argsort(-sims)[:k]
        neighbors: list[dict] = []
        clusters: list[int] = []
        for rank, idx in enumerate(top_idx, start=1):
            row = self.defect_meta[int(idx)]
            cid = int(row["cluster_id"])
            clusters.append(cid)
            neighbors.append(
                {
                    "rank": rank,
                    "cosine_similarity": round(float(sims[int(idx)]), 4),
                    "defect_idx": int(row["defect_idx"]),
                    "image_id": int(row["image_id"]),
                    "stem": str(row["stem"]),
                    "group_id": int(row["group_id"]),
                    "size_cat": str(row["size_cat"]),
                    "bw_px": float(row["bw_px"]),
                    "bh_px": float(row["bh_px"]),
                    "area_px": float(row["area_px"]),
                    "unsupervised_visual_cluster_id": cid,
                }
            )
        top_cid, count = Counter(clusters).most_common(1)[0]
        cluster_summary = {
            "unsupervised_visual_cluster_id": int(top_cid),
            "vote_count": int(count),
            "top_k": k,
            "vote_share": round(float(count / k), 4),
            "note": (
                "Majority vote among top-K nearest IRuDD defect crops (unsupervised K-means k=4). "
                "NOT a verified defect class or label."
            ),
        }
        return neighbors, cluster_summary

    def _query_whole_index(self, query_vec: np.ndarray, top_k: int) -> list[dict]:
        sims = self.whole_embs @ query_vec
        k = max(1, min(int(top_k), len(sims)))
        top_idx = np.argsort(-sims)[:k]
        neighbors: list[dict] = []
        for rank, idx in enumerate(top_idx, start=1):
            row = self.whole_meta[int(idx)]
            neighbors.append(
                {
                    "rank": rank,
                    "cosine_similarity": round(float(sims[int(idx)]), 4),
                    "image_id": int(row["image_id"]),
                    "stem": str(row["stem"]),
                    "group_id": int(row["group_id"]),
                    "num_boxes": int(row["num_boxes"]),
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                }
            )
        return neighbors

    def predict(
        self,
        img_bgr: np.ndarray,
        mode: str = "whole_image",
        top_k: int = 5,
        crop_box: tuple[float, float, float, float] | None = None,
        include_embedding: bool = False,
    ) -> dict:
        if mode not in ("whole_image", "crop"):
            raise ValueError(f"Invalid DINOv2 mode '{mode}'. Expected 'whole_image' or 'crop'.")
        top_k = max(1, min(20, int(top_k)))

        pil_rgb = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        h, w = img_bgr.shape[:2]

        applied_crop_xyxy: list[int] | None = None
        if mode == "crop":
            if crop_box is not None:
                input_pil, applied_crop_xyxy = self._crop_around_box(pil_rgb, crop_box)
            else:
                input_pil = pil_rgb
                applied_crop_xyxy = [0, 0, w, h]
            input_size = self.crop_image_size
        else:
            input_pil = pil_rgb
            input_size = self.whole_image_size

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        vec = self._extract_cls(input_pil, input_size)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        l2_norm = float(np.linalg.norm(vec))
        is_finite = bool(np.all(np.isfinite(vec)))

        cluster_info = None
        if mode == "crop":
            neighbors, cluster_info = self._query_defect_index(vec, top_k=top_k)
            index_name = "defect_crop_cls"
            index_size = int(self.defect_embs.shape[0])
        else:
            neighbors = self._query_whole_index(vec, top_k=top_k)
            index_name = "whole_image_cls"
            index_size = int(self.whole_embs.shape[0])

        payload: dict = {
            "model_id": self.model_id,
            "model_type": "frozen_pretrained_feature_extractor",
            "fine_tuned": False,
            "mode": mode,
            "input_size": input_size,
            "applied_crop_xyxy": applied_crop_xyxy,
            "embedding_dim": self.hidden_dim,
            "patch_size": self.patch_size,
            "l2_norm": round(l2_norm, 6),
            "is_finite": is_finite,
            "reference_index": index_name,
            "reference_index_size": index_size,
            "top_k": len(neighbors),
            "max_cosine_similarity": neighbors[0]["cosine_similarity"] if neighbors else None,
            "nearest_neighbors": neighbors,
            "nearest_visual_cluster": cluster_info,
            "device": self.device_str,
            "inference_ms": round(infer_ms, 2),
            "embedding_preview": [round(float(x), 6) for x in vec[:8]],
            "limitations_note": DINOV2_LIMITATIONS_NOTE,
        }
        if include_embedding:
            payload["embedding"] = [round(float(x), 6) for x in vec.tolist()]
        return payload
