"""Automated deployment validation suite (no training, no dataset access, no dummy outputs).

Run with:
    python tests/test_inference.py
"""

from __future__ import annotations

import ast
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.verify_model import verify_all


def test_training_independence() -> None:
    """Inspect inference/ and api/ source files to verify zero training code or hardcoded local paths."""
    forbidden_tokens = [
        ".train(",
        "optimizer",
        "backward(",
        "KCenterGreedy",
        "D:\\Industry",
        "D:/Industry",
        "archive/IRuDD",
    ]
    checked = 0
    for folder in ("inference", "api"):
        for py in (PROJECT_ROOT / folder).glob("*.py"):
            src = py.read_text(encoding="utf-8")
            ast.parse(src)
            for tok in forbidden_tokens:
                assert tok not in src, f"Forbidden token '{tok}' found in {py}"
            checked += 1
    print(f"[PASS] Training independence & portability check ({checked} Python modules verified)")


def test_model_loading_and_inference() -> None:
    from inference.predictor import RubberDefectPredictor

    ext_img = PROJECT_ROOT / "examples" / "input" / "external_sample.jpg"
    irudd_img = PROJECT_ROOT / "examples" / "input" / "irudd_test_8784.jpg"
    assert ext_img.exists() and irudd_img.exists(), "Example input images missing!"

    with tempfile.TemporaryDirectory() as tmp:
        predictor = RubberDefectPredictor(output_dir=tmp)
        assert predictor.yolo is not None
        assert predictor.patchcore is not None
        assert predictor.patchcore.memory_bank_shape == [10976, 1536]

        # Test 1: external image (full_frame_roi=True)
        res_ext = predictor.predict(ext_img, full_frame_roi=True)
        assert res_ext["success"] is True
        assert res_ext["yolo"]["detection_count"] >= 1
        assert res_ext["patchcore"]["anomaly_score"] > 0
        for k in ("original", "yolo_annotated", "anomaly_heatmap", "overlay", "combined"):
            p = res_ext["visualizations"][k]
            assert p and Path(p).exists(), f"Missing visualization: {k}"
        print(
            f"[PASS] External sample ({predictor.yolo.device}/{predictor.patchcore.device_str}): "
            f"YOLO={res_ext['yolo']['detection_count']} dets, "
            f"PatchCore={res_ext['patchcore']['anomaly_score']} "
            f"({res_ext['processing_time_ms']} ms)"
        )

        # Test 2: IRuDD test image (default ROI)
        res_ir = predictor.predict(irudd_img, full_frame_roi=False)
        assert res_ir["success"] is True
        assert res_ir["patchcore"]["roi_box_xyxy"] == [192, 0, 1088, 960]
        print(
            f"[PASS] IRuDD test 8784: YOLO={res_ir['yolo']['detection_count']} dets, "
            f"PatchCore={res_ir['patchcore']['anomaly_score']} "
            f"({res_ir['processing_time_ms']} ms)"
        )

        # Test 3: grayscale, RGBA, invalid array, missing file
        img_bgr = cv2.imread(str(ext_img))
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        rgba = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2BGRA)
        assert predictor.predict(gray, filename="gray.png", save_visuals=False)["success"] is True
        assert predictor.predict(rgba, filename="rgba.png", save_visuals=False)["success"] is True

        try:
            predictor.predict(np.zeros((20, 20, 3), dtype=np.uint8))
            raise AssertionError("Should have rejected 20x20 image")
        except ValueError:
            pass

        try:
            predictor.predict(PROJECT_ROOT / "examples" / "input" / "does_not_exist.jpg")
            raise AssertionError("Should have raised FileNotFoundError")
        except FileNotFoundError:
            pass

        # Test 4: confirm model singleton reuse (object identities unchanged)
        yolo_obj = predictor.yolo.model
        pc_obj = predictor.patchcore.model
        res_rep = predictor.predict(ext_img, full_frame_roi=True, save_visuals=False)
        assert predictor.yolo.model is yolo_obj and predictor.patchcore.model is pc_obj
        print(f"[PASS] Singleton reuse & edge cases (warmed={res_rep['processing_time_ms']} ms)")


def test_cpu_fallback() -> None:
    from inference.predictor import RubberDefectPredictor

    ext_img = PROJECT_ROOT / "examples" / "input" / "external_sample.jpg"
    pred_cpu = RubberDefectPredictor(device="cpu")
    res = pred_cpu.predict(ext_img, full_frame_roi=True, save_visuals=False)
    assert res["success"] is True
    assert res["yolo"]["device"] == "cpu"
    assert res["patchcore"]["device"] == "cpu"
    print(
        f"[PASS] CPU fallback: YOLO={res['yolo']['detection_count']} dets "
        f"({res['yolo']['inference_ms']} ms), PatchCore={res['patchcore']['anomaly_score']} "
        f"({res['patchcore']['inference_ms']} ms)"
    )


def test_fastapi_endpoints() -> None:
    from api.app import app

    client = TestClient(app)
    ext_bytes = (PROJECT_ROOT / "examples" / "input" / "external_sample.jpg").read_bytes()

    r_health = client.get("/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["yolo_checkpoint_exists"] is True
    assert h["patchcore_checkpoint_exists"] is True
    print(f"[PASS] GET /health -> {h}")

    r_pred = client.post(
        "/predict?full_frame_roi=true&include_base64=true",
        files={"file": ("external_sample.jpg", ext_bytes, "image/jpeg")},
    )
    assert r_pred.status_code == 200, r_pred.text
    p = r_pred.json()
    assert p["success"] is True and p["yolo"] is not None and p["patchcore"] is not None
    assert p["visualization_urls"]["combined"].startswith("/outputs/")
    assert p["visualizations_base64"]["combined"].startswith("data:image/jpeg;base64,")

    # Fetch static served visualization
    r_img = client.get(p["visualization_urls"]["combined"])
    assert r_img.status_code == 200 and len(r_img.content) > 1000

    r_yolo = client.post("/predict/yolo", files={"file": ("ext.jpg", ext_bytes, "image/jpeg")})
    assert r_yolo.status_code == 200 and r_yolo.json()["patchcore"] is None

    r_pc = client.post(
        "/predict/patchcore?full_frame_roi=true",
        files={"file": ("ext.jpg", ext_bytes, "image/jpeg")},
    )
    assert r_pc.status_code == 200 and r_pc.json()["yolo"] is None

    r_batch = client.post(
        "/predict/batch?mode=both&full_frame_roi=true",
        files=[
            ("files", ("a.jpg", ext_bytes, "image/jpeg")),
            ("files", ("b.jpg", ext_bytes, "image/jpeg")),
        ],
    )
    assert r_batch.status_code == 200 and r_batch.json()["count"] == 2

    # Negative tests
    r_bad = client.post("/predict", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")})
    assert r_bad.status_code == 400
    r_miss = client.post("/predict")
    assert r_miss.status_code == 422

    print("[PASS] FastAPI /health, /predict, /predict/yolo, /predict/patchcore, /predict/batch, static /outputs, errors")


def test_dinov2_inference_and_api() -> None:
    import json
    from api.app import app
    from inference.dinov2_inference import DINOv2Inference
    from inference.preprocessing import load_image_input

    ext_img = PROJECT_ROOT / "examples" / "input" / "external_sample.jpg"
    irudd_img = PROJECT_ROOT / "examples" / "input" / "irudd_test_8784.jpg"
    ext_bgr, _ = load_image_input(ext_img)
    ir_bgr, _ = load_image_input(irudd_img)

    # GPU / auto inference
    dino = DINOv2Inference(device="auto")
    r_whole = dino.predict(ext_bgr, mode="whole_image", top_k=5)
    r_crop = dino.predict(ext_bgr, mode="crop", top_k=5, crop_box=(292.0, 205.4, 320.0, 231.2))
    r_ir = dino.predict(ir_bgr, mode="crop", top_k=5, crop_box=(559.0, 12.6, 605.3, 66.9))
    r_emb = dino.predict(ext_bgr, mode="crop", top_k=3, crop_box=(292.0, 205.4, 320.0, 231.2), include_embedding=True)

    assert r_whole["is_finite"] is True and abs(r_whole["l2_norm"] - 1.0) < 1e-4
    assert r_crop["is_finite"] is True and abs(r_crop["l2_norm"] - 1.0) < 1e-4
    assert r_crop["fine_tuned"] is False and r_crop["model_type"] == "frozen_pretrained_feature_extractor"
    assert len(r_emb["embedding"]) == 768 and all(np.isfinite(r_emb["embedding"]))
    print(
        f"[PASS] DINOv2 {dino.device_str} whole_image: max_sim={r_whole['max_cosine_similarity']}, "
        f"{r_whole['inference_ms']} ms"
    )
    print(
        f"[PASS] DINOv2 {dino.device_str} crop (external pit): max_sim={r_crop['max_cosine_similarity']}, "
        f"cluster={r_crop['nearest_visual_cluster']['unsupervised_visual_cluster_id']}, "
        f"{r_crop['inference_ms']} ms"
    )
    print(
        f"[PASS] DINOv2 {dino.device_str} crop (IRuDD 8784): max_sim={r_ir['max_cosine_similarity']}, "
        f"top1_group={r_ir['nearest_neighbors'][0]['group_id']}, {r_ir['inference_ms']} ms"
    )

    # CPU fallback
    dino_cpu = DINOv2Inference(device="cpu")
    r_cpu = dino_cpu.predict(ext_bgr, mode="crop", top_k=5, crop_box=(292.0, 205.4, 320.0, 231.2))
    assert r_cpu["is_finite"] is True and r_cpu["device"] == "cpu"
    print(
        f"[PASS] DINOv2 CPU fallback crop: max_sim={r_cpu['max_cosine_similarity']}, "
        f"{r_cpu['inference_ms']} ms"
    )

    # FastAPI endpoint tests
    client = TestClient(app)
    ext_bytes = ext_img.read_bytes()

    rh = client.get("/health")
    assert rh.status_code == 200
    h = rh.json()
    assert h["dinov2_artifacts_exist"] is True and "dinov2" in h["available_components"]

    rd_crop = client.post(
        "/predict/dinov2?mode=crop&top_k=5&crop_box=292.0,205.4,320.0,231.2",
        files={"file": ("external_sample.jpg", ext_bytes, "image/jpeg")},
    )
    assert rd_crop.status_code == 200
    rd_whole = client.post(
        "/predict/dinov2?mode=whole_image&top_k=5",
        files={"file": ("external_sample.jpg", ext_bytes, "image/jpeg")},
    )
    assert rd_whole.status_code == 200

    # Negative cases
    assert client.post("/predict/dinov2", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")}).status_code == 400
    assert client.post("/predict/dinov2?crop_box=1,2,3", files={"file": ("e.jpg", ext_bytes, "image/jpeg")}).status_code == 400
    assert client.post("/predict/dinov2").status_code == 422

    # Verify /health reflects dinov2_loaded=True
    assert client.get("/health").json()["dinov2_loaded"] is True

    out_json = PROJECT_ROOT / "examples" / "output" / "dinov2_crop_sample_response.json"
    out_json.write_text(json.dumps(rd_crop.json(), indent=2), encoding="utf-8")
    print("[PASS] FastAPI POST /predict/dinov2 (crop, whole_image, 400/422 errors, /health) & sample JSON saved")


if __name__ == "__main__":
    assert verify_all(), "Artifact verification failed"
    test_training_independence()
    test_model_loading_and_inference()
    test_cpu_fallback()
    test_fastapi_endpoints()
    test_dinov2_inference_and_api()
    print("\nALL DEPLOYMENT VALIDATION TESTS PASSED.")
