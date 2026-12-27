"""Verify that all deployed model artifacts exist, match exact SHA-256 checksums, and configs are valid.

Usage:
    python scripts/verify_model.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def verify_all() -> bool:
    ok = True
    print(f"Verifying deployment package at: {PROJECT_ROOT}\n")

    cfg_path = PROJECT_ROOT / "config" / "inference_config.yaml"
    if not cfg_path.exists():
        print(f"[FAIL] Missing inference config: {cfg_path}")
        return False
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    print(f"[OK]   Config loaded: model_version={cfg['model_version']}")

    yolo_cfg = yaml.safe_load((PROJECT_ROOT / cfg["yolo"]["config_path"]).read_text(encoding="utf-8"))
    pc_cfg = yaml.safe_load((PROJECT_ROOT / cfg["patchcore"]["config_path"]).read_text(encoding="utf-8"))
    dino_cfg = yaml.safe_load((PROJECT_ROOT / cfg["dinov2"]["config_path"]).read_text(encoding="utf-8"))
    dino_dir = PROJECT_ROOT / cfg["dinov2"]["model_dir"]
    dino_refs = dino_cfg["reference_artifacts"]

    checks = [
        (
            "YOLO11s checkpoint",
            PROJECT_ROOT / cfg["yolo"]["weights_path"],
            yolo_cfg["sha256"].upper(),
            yolo_cfg["file_size_bytes"],
        ),
        (
            "PatchCore memory bank",
            PROJECT_ROOT / cfg["patchcore"]["weights_path"],
            pc_cfg["sha256"].upper(),
            pc_cfg["file_size_bytes"],
        ),
        (
            "PatchCore frozen thresholds",
            PROJECT_ROOT / cfg["patchcore"]["thresholds_path"],
            pc_cfg["thresholds_sha256"].upper(),
            None,
        ),
        (
            "DINOv2 defect-crop embeddings",
            dino_dir / dino_refs["defect_crop_embeddings"]["file"],
            dino_refs["defect_crop_embeddings"]["sha256"].upper(),
            dino_refs["defect_crop_embeddings"]["size_bytes"],
        ),
        (
            "DINOv2 defect metadata CSV",
            dino_dir / dino_refs["defect_metadata"]["file"],
            dino_refs["defect_metadata"]["sha256"].upper(),
            dino_refs["defect_metadata"]["size_bytes"],
        ),
        (
            "DINOv2 whole-image embeddings",
            dino_dir / dino_refs["whole_image_embeddings"]["file"],
            dino_refs["whole_image_embeddings"]["sha256"].upper(),
            dino_refs["whole_image_embeddings"]["size_bytes"],
        ),
        (
            "DINOv2 whole-image metadata CSV",
            dino_dir / dino_refs["whole_image_metadata"]["file"],
            dino_refs["whole_image_metadata"]["sha256"].upper(),
            dino_refs["whole_image_metadata"]["size_bytes"],
        ),
    ]

    for label, path, expected_hash, expected_bytes in checks:
        if not path.exists():
            print(f"[FAIL] {label} MISSING: {path}")
            ok = False
            continue
        actual_bytes = path.stat().st_size
        actual_hash = sha256_file(path)
        size_ok = (expected_bytes is None) or (actual_bytes == expected_bytes)
        hash_ok = actual_hash == expected_hash
        status = "OK" if (size_ok and hash_ok) else "FAIL"
        if status == "FAIL":
            ok = False
        print(f"[{status:4}] {label}: {path.relative_to(PROJECT_ROOT)} ({actual_bytes / (1024*1024):.2f} MB)")
        if not size_ok:
            print(f"       Expected size: {expected_bytes} bytes, got {actual_bytes} bytes")
        if not hash_ok:
            print(f"       Expected SHA-256: {expected_hash}")
            print(f"       Actual   SHA-256: {actual_hash}")

    # Verify class mapping & thresholds content
    classes = yolo_cfg.get("classes", {})
    if classes != {0: "defect"}:
        print(f"[FAIL] Unexpected YOLO class mapping: {classes}")
        ok = False
    else:
        print(f"[OK]   YOLO class mapping: {classes}")

    thr_path = PROJECT_ROOT / cfg["patchcore"]["thresholds_path"]
    if thr_path.exists():
        thr = json.loads(thr_path.read_text(encoding="utf-8"))
        for k in ("heatmap_vmin", "heatmap_vmax", "pixel_threshold_frozen", "image_threshold_frozen"):
            if k not in thr:
                print(f"[FAIL] Missing threshold key '{k}' in {thr_path}")
                ok = False
        print(
            f"[OK]   Frozen thresholds: vmin={thr['heatmap_vmin']}, vmax={thr['heatmap_vmax']}, "
            f"pixel_thr={thr['pixel_threshold_frozen']}, image_thr={thr['image_threshold_frozen']}"
        )

    print("\n" + ("ALL ARTIFACT CHECKS PASSED." if ok else "VERIFICATION FAILED."))
    return ok


if __name__ == "__main__":
    sys.exit(0 if verify_all() else 1)
