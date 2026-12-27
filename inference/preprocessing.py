"""Image loading, validation, and ROI preprocessing utilities."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MIN_IMAGE_DIM = 64
MAX_IMAGE_DIM = 8000


def decode_image_bytes(
    data: bytes,
    filename: str = "upload.jpg",
    min_dim: int = MIN_IMAGE_DIM,
    max_dim: int = MAX_IMAGE_DIM,
) -> np.ndarray:
    """Validate and decode raw uploaded image bytes into a BGR uint8 array."""
    if not data:
        raise ValueError("Uploaded image file is empty.")
    arr = np.frombuffer(data, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(
            f"Could not decode image '{filename}'. Expected a valid RGB/JPEG/PNG image."
        )
    return validate_image_array(img_bgr, min_dim=min_dim, max_dim=max_dim)


def load_image_input(
    image: str | Path | np.ndarray | bytes,
    filename: str | None = None,
    min_dim: int = MIN_IMAGE_DIM,
    max_dim: int = MAX_IMAGE_DIM,
) -> tuple[np.ndarray, str]:
    """Accept an image path, raw bytes, or NumPy array (BGR/RGB/gray/BGRA) and return (img_bgr, image_name)."""
    if isinstance(image, (str, Path)):
        p = Path(image)
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"Image file not found: {p}")
        img_bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"Could not decode image file: {p}")
        return validate_image_array(img_bgr, min_dim=min_dim, max_dim=max_dim), filename or p.name

    if isinstance(image, (bytes, bytearray)):
        name = filename or "upload.jpg"
        return decode_image_bytes(bytes(image), filename=name, min_dim=min_dim, max_dim=max_dim), name

    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        return validate_image_array(arr, min_dim=min_dim, max_dim=max_dim), filename or "array_input.jpg"

    raise TypeError(
        f"Unsupported image input type '{type(image).__name__}'. Expected path, bytes, or numpy.ndarray."
    )


def validate_image_array(
    img_bgr: np.ndarray,
    min_dim: int = MIN_IMAGE_DIM,
    max_dim: int = MAX_IMAGE_DIM,
) -> np.ndarray:
    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError(f"Expected 3-channel color image (H, W, 3), got shape {img_bgr.shape}.")
    h, w = img_bgr.shape[:2]
    if h < min_dim or w < min_dim:
        raise ValueError(
            f"Image resolution too small ({w}x{h}); minimum supported size is {min_dim}x{min_dim}."
        )
    if h > max_dim or w > max_dim:
        raise ValueError(
            f"Image resolution too large ({w}x{h}); maximum supported size is {max_dim}x{max_dim}."
        )
    return img_bgr


def compute_roi_box(
    w: int,
    h: int,
    x0_norm: float = 0.15,
    x1_norm: float = 0.85,
    y0_norm: float = 0.0,
    y1_norm: float = 1.0,
) -> tuple[int, int, int, int]:
    """Compute pixel ROI rectangle (rx0, ry0, rx1, ry1) clipped cleanly to image bounds."""
    rx0 = max(0, min(w - 1, int(round(x0_norm * w))))
    rx1 = max(rx0 + 1, min(w, int(round(x1_norm * w))))
    ry0 = max(0, min(h - 1, int(round(y0_norm * h))))
    ry1 = max(ry0 + 1, min(h, int(round(y1_norm * h))))
    return rx0, ry0, rx1, ry1
