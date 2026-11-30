"""Phase 2 verification tests for SmartRoad-AI YOLOv12 image detection and deduplication."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app import app, ensure_schema  # noqa: E402
from extensions import db  # noqa: E402
from models import Detection, ImageAnalysis, PotholeCluster  # noqa: E402


def _make_clean_road_png() -> bytes:
    """Create a smooth dark-gray road image with no potholes."""
    img = np.full((480, 640, 3), 90, dtype=np.uint8)
    cv2.line(img, (315, 0), (315, 480), (210, 210, 210), 4)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def run_tests() -> None:
    created_detection_ids: list[int] = []
    created_analysis_ids: list[int] = []
    created_files: list[Path] = []

    with app.app_context():
        ensure_schema()
        baseline_count = Detection.query.count()
        print(f"Baseline detection rows preserved: {baseline_count}")
        assert baseline_count >= 19

        client = app.test_client()

        # 1. Existing endpoints still work
        for path in (
            "/",
            "/api/detections",
            "/api/crowd-confirmation",
            "/api/road-health",
            "/api/final-assessment",
            "/dashboard",
            "/test-image",
        ):
            resp = client.get(path)
            assert resp.status_code == 200, f"{path} returned {resp.status_code}"
        print("[PASS] All existing endpoints and /test-image returned HTTP 200")

        # 2. Invalid file type rejected safely
        bad_resp = client.post(
            "/api/detect-image",
            data={"image": (io.BytesIO(b"not an image"), "malware.txt")},
            content_type="multipart/form-data",
        )
        assert bad_resp.status_code == 400
        print("[PASS] Invalid file extension rejected with HTTP 400")

        # 3. Clean road image -> No Pothole Detected (stored in image_analyses only)
        clean_bytes = _make_clean_road_png()
        clean_resp = client.post(
            "/api/detect-image",
            data={
                "image": (io.BytesIO(clean_bytes), "clean_road.png"),
                "vehicle_id": "TEST_PHASE2_CLEAN",
                "latitude": "12.9720",
                "longitude": "77.5950",
            },
            content_type="multipart/form-data",
        )
        assert clean_resp.status_code == 200, clean_resp.get_json()
        clean_json = clean_resp.get_json()
        assert clean_json["pothole_detected"] is False
        assert clean_json["status_label"] == "No Pothole Detected"
        assert clean_json["detection_id"] is None
        created_analysis_ids.append(clean_json["analysis_id"])
        created_files.extend(
            [
                BACKEND_DIR / "media" / clean_json["original_image_path"],
                BACKEND_DIR / "media" / clean_json["annotated_image_path"],
            ]
        )
        assert Detection.query.count() == baseline_count
        print("[PASS] Clean road returned 'No Pothole Detected' without false detection row")

        # 4. Pothole image (dataset/road.jpg) with 0 vibration -> CAMERA detection
        sample_img = PROJECT_ROOT / "dataset" / "road.jpg"
        assert sample_img.exists(), f"Missing {sample_img}"
        with sample_img.open("rb") as fh:
            cam_resp = client.post(
                "/api/detect-image",
                data={
                    "image": (fh, "road.jpg"),
                    "vehicle_id": "TEST_PHASE2_CAM",
                    "latitude": "12.9800",
                    "longitude": "77.6000",
                    "acceleration": "0",
                    "source_mode": "upload",
                },
                content_type="multipart/form-data",
            )
        assert cam_resp.status_code == 200, cam_resp.get_json()
        cam_json = cam_resp.get_json()
        assert cam_json["pothole_detected"] is True
        assert cam_json["pothole_count"] >= 1
        assert cam_json["detection_method"] == "CAMERA"
        assert cam_json["deduplicated"] is False
        assert cam_json["detection_id"] is not None
        created_detection_ids.append(cam_json["detection_id"])
        created_analysis_ids.append(cam_json["analysis_id"])
        created_files.extend(
            [
                BACKEND_DIR / "media" / cam_json["original_image_path"],
                BACKEND_DIR / "media" / cam_json["annotated_image_path"],
            ]
        )

        # Verify media serving works
        media_resp = client.get(cam_json["annotated_image_url"])
        assert media_resp.status_code == 200 and len(media_resp.data) > 1000
        media_resp.close()
        print(
            f"[PASS] YOLOv12 detected {cam_json['pothole_count']} pothole(s), "
            f"conf={cam_json['max_confidence']}, severity={cam_json['severity']}, "
            f"method={cam_json['detection_method']}"
        )

        # 5. Deduplication: VIBRATION followed by CAMERA at same spot -> BOTH (no double count)
        vib_resp = client.post(
            "/api/detection",
            json={
                "vehicle_id": "TEST_PHASE2_DEDUP",
                "latitude": 12.9900,
                "longitude": 77.6100,
                "acceleration": 2.45,
                "severity": "MEDIUM",
            },
        )
        assert vib_resp.status_code == 200
        vib_json = vib_resp.get_json()
        vib_det_id = vib_json["detection_id"]
        created_detection_ids.append(vib_det_id)
        count_after_vib = Detection.query.count()

        with sample_img.open("rb") as fh:
            merged_resp = client.post(
                "/api/detect-image",
                data={
                    "image": (fh, "road_dedup.jpg"),
                    "vehicle_id": "TEST_PHASE2_DEDUP",
                    "latitude": "12.99001",
                    "longitude": "77.61001",
                    "source_mode": "camera",
                },
                content_type="multipart/form-data",
            )
        assert merged_resp.status_code == 200
        merged_json = merged_resp.get_json()
        assert merged_json["deduplicated"] is True
        assert merged_json["detection_id"] == vib_det_id
        assert merged_json["detection_method"] == "BOTH"
        assert Detection.query.count() == count_after_vib
        created_analysis_ids.append(merged_json["analysis_id"])
        created_files.extend(
            [
                BACKEND_DIR / "media" / merged_json["original_image_path"],
                BACKEND_DIR / "media" / merged_json["annotated_image_path"],
            ]
        )
        print("[PASS] Vibration + Camera at same GPS merged into 'BOTH' without double-counting")

        # 6. IoT Vibration-Triggered Capture (/api/vibration-capture)
        # 6a. Low vibration below threshold -> skipped without camera/YOLO
        low_vib_resp = client.post(
            "/api/vibration-capture",
            json={
                "vehicle_id": "TEST_IOT_V01",
                "latitude": 12.9950,
                "longitude": 77.6150,
                "acceleration": 0.6,
            },
        )
        assert low_vib_resp.status_code == 200
        assert low_vib_resp.get_json()["proceed"] is False
        print("[PASS] Low vibration below threshold skipped capture safely")

        # 6b. High vibration + clean road -> YOLOv12 rejects pothole -> proceed=False, NO Detection row
        before_iot_clean = Detection.query.count()
        iot_clean_resp = client.post(
            "/api/vibration-capture",
            data={
                "image": (io.BytesIO(clean_bytes), "false_bump.png"),
                "vehicle_id": "TEST_IOT_V01",
                "latitude": "12.9950",
                "longitude": "77.6150",
                "acceleration": "2.40",
            },
            content_type="multipart/form-data",
        )
        assert iot_clean_resp.status_code == 200
        iot_clean_json = iot_clean_resp.get_json()
        assert iot_clean_json["proceed"] is False
        assert iot_clean_json["pothole_detected"] is False
        assert iot_clean_json["detection_id"] is None
        assert Detection.query.count() == before_iot_clean
        created_analysis_ids.append(iot_clean_json["analysis_id"])
        created_files.extend(
            [
                BACKEND_DIR / "media" / iot_clean_json["original_image_url"].replace("/api/media/", ""),
                BACKEND_DIR / "media" / iot_clean_json["annotated_image_url"].replace("/api/media/", ""),
            ]
        )
        print("[PASS] Vibration + non-pothole image stopped without creating pothole record")

        # 6c. High vibration + pothole image -> YOLOv12 confirms -> proceed=True, Detection created
        with sample_img.open("rb") as fh:
            iot_pothole_resp = client.post(
                "/api/vibration-capture",
                data={
                    "image": (fh, "iot_pothole.jpg"),
                    "vehicle_id": "TEST_IOT_V01",
                    "latitude": "12.9960",
                    "longitude": "77.6160",
                    "acceleration": "2.75",
                },
                content_type="multipart/form-data",
            )
        assert iot_pothole_resp.status_code == 200
        iot_pothole_json = iot_pothole_resp.get_json()
        assert iot_pothole_json["proceed"] is True
        assert iot_pothole_json["pothole_detected"] is True
        assert iot_pothole_json["detection_method"] == "BOTH"
        assert iot_pothole_json["detection_id"] is not None
        created_detection_ids.append(iot_pothole_json["detection_id"])
        created_analysis_ids.append(iot_pothole_json["analysis_id"])
        created_files.extend(
            [
                BACKEND_DIR / "media" / iot_pothole_json["original_image_url"].replace("/api/media/", ""),
                BACKEND_DIR / "media" / iot_pothole_json["annotated_image_url"].replace("/api/media/", ""),
            ]
        )
        print("[PASS] Vibration + pothole image confirmed by YOLOv12 -> proceeded with Detection")

        # Cleanup synthetic test artifacts so DB stays clean
        affected_cluster_ids = set()
        for aid in created_analysis_ids:
            row = db.session.get(ImageAnalysis, aid)
            if row:
                db.session.delete(row)
        db.session.flush()
        for did in set(created_detection_ids):
            row = db.session.get(Detection, did)
            if row:
                if row.cluster_id:
                    affected_cluster_ids.add(row.cluster_id)
                db.session.delete(row)
        db.session.commit()
        for cid in affected_cluster_ids:
            if Detection.query.filter_by(cluster_id=cid).count() == 0:
                cl = db.session.get(PotholeCluster, cid)
                if cl:
                    db.session.delete(cl)
        db.session.commit()
        for fpath in created_files:
            try:
                fpath.unlink(missing_ok=True)
            except PermissionError:
                pass
        assert Detection.query.count() == baseline_count
        print("[PASS] Cleanup completed; existing database records intact.")


if __name__ == "__main__":
    run_tests()
