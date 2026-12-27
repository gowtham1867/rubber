"""CLI inference script using the existing trained YOLO11s + PatchCore models (no training).

Usage:
    python scripts/run_inference.py --image examples/input/external_sample.jpg --full-frame-roi
    python scripts/run_inference.py --image examples/input/irudd_test_8784.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from inference.predictor import RubberDefectPredictor


def main() -> int:
    parser = argparse.ArgumentParser(description="Run trained rubber defect detection inference.")
    parser.add_argument("--image", required=True, help="Path to input rubber image.")
    parser.add_argument(
        "--mode",
        choices=["both", "yolo", "patchcore"],
        default="both",
        help="Run both models (default), YOLO11s only, or PatchCore only.",
    )
    parser.add_argument("--conf", type=float, default=None, help="YOLO confidence threshold override.")
    parser.add_argument("--iou", type=float, default=None, help="YOLO NMS IoU threshold override.")
    parser.add_argument(
        "--full-frame-roi",
        action="store_true",
        help="Use full image ROI for PatchCore (recommended for pre-cropped rubber sheets without side fixtures).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Inference device ('auto' uses CUDA if available, otherwise CPU).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to save visualization images (defaults to config/inference_config.yaml outputs.directory).",
    )
    parser.add_argument(
        "--no-save-visuals",
        action="store_true",
        help="Skip writing annotated/heatmap visualization images.",
    )
    args = parser.parse_args()

    predictor = RubberDefectPredictor(
        device=args.device,
        load_yolo=args.mode in ("both", "yolo"),
        load_patchcore=args.mode in ("both", "patchcore"),
        output_dir=args.output_dir,
    )
    result = predictor.predict(
        args.image,
        mode=args.mode,
        conf=args.conf,
        iou=args.iou,
        full_frame_roi=args.full_frame_roi,
        save_visuals=not args.no_save_visuals,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
