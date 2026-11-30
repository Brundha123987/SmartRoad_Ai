"""Phase 3 verification tests: continuous vibration state machine and 5s video analysis."""

from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app import app, ensure_schema  # noqa: E402
from extensions import db  # noqa: E402
from models import Detection, RoadConditionEvent, VehicleState  # noqa: E402
from services.video_analyzer import (  # noqa: E402
    CONDITION_GRAVEL_UNEVEN,
    CONDITION_NORMAL_OTHER_SOURCE,
    CONDITION_ROUGH_DAMAGED,
    CONDITION_UNKNOWN,
    CONDITION_UNPAVED_OFFROAD,
    POOR_ROAD_ALERT_MESSAGE,
)


def _write_mp4_bytes(frame_fn, num_frames: int = 25, fps: float = 5.0) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(tmp_path), fourcc, fps, (640, 480))
        assert writer.isOpened()
        for i in range(num_frames):
            writer.write(frame_fn(i))
        writer.release()
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


def _smooth_road_frame(_idx: int) -> np.ndarray:
    img = np.full((480, 640, 3), 85, dtype=np.uint8)
    cv2.line(img, (318, 0), (318, 480), (220, 220, 220), 4)
    return img


def _unpaved_offroad_frame(idx: int) -> np.ndarray:
    rng = np.random.default_rng(42 + idx)
    # Brown/ochre unpaved dirt base in BGR (low B, medium G, higher R)
    base = np.zeros((480, 640, 3), dtype=np.uint8)
    base[:, :, 0] = 48
    base[:, :, 1] = 105
    base[:, :, 2] = 152
    noise = rng.integers(-45, 45, size=(480, 640, 1), dtype=np.int16)
    noisy = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return noisy


def _pothole_video_frame(base_img: np.ndarray):
    resized = cv2.resize(base_img, (640, 480))
    return lambda _idx: resized


def run_tests() -> None:
    created_event_ids: list[int] = []
    created_files: list[Path] = []
    test_vid_id = "TEST_PHASE3_VEH"

    with app.app_context():
        ensure_schema()
        baseline_detections = Detection.query.count()
        client = app.test_client()

        # Reset test vehicle state
        reset_resp = client.post("/api/road-condition/reset", json={"vehicle_id": test_vid_id})
        assert reset_resp.status_code == 200

        # 1. Existing /test-road-condition UI works
        assert client.get("/test-road-condition").status_code == 200

        # 2. Case A: Normal road readings -> NORMAL, no video triggered
        r_norm = client.post(
            "/api/telemetry/vibration",
            json={
                "vehicle_id": test_vid_id,
                "acceleration": 0.95,
                "latitude": 12.9716,
                "longitude": 77.5946,
                "timestamp_offset_sec": 0,
            },
        )
        assert r_norm.status_code == 200
        t_norm = r_norm.get_json()["telemetry"]
        assert t_norm["current_state"] == "NORMAL"
        assert t_norm["should_record_video"] is False
        print("[PASS] Case A: Normal vibration stays in NORMAL state without video recording")

        # 3. Case B: Isolated spike -> POTHOLE_EVENT
        r_spike = client.post(
            "/api/telemetry/vibration",
            json={
                "vehicle_id": test_vid_id,
                "acceleration": 2.45,
                "latitude": 12.9718,
                "longitude": 77.5948,
                "timestamp_offset_sec": 0.2,
            },
        )
        assert r_spike.status_code == 200
        t_spike = r_spike.get_json()["telemetry"]
        assert t_spike["event_state"] == "POTHOLE_EVENT"
        assert t_spike["should_capture_pothole_image"] is True
        assert t_spike["should_record_video"] is False
        print("[PASS] Case B: Isolated spike triggers POTHOLE_EVENT image capture")

        # Reset before continuous vibration test
        client.post("/api/road-condition/reset", json={"vehicle_id": test_vid_id})

        # 4. Case C: Continuous vibration for 5s -> ROUGH_ROAD_ANALYSIS & trigger video
        r_cont = client.post(
            "/api/telemetry/vibration",
            json={
                "vehicle_id": test_vid_id,
                "samples": [
                    {"acceleration": 2.1, "latitude": 12.972, "longitude": 77.595, "timestamp_offset_sec": t}
                    for t in (0, 1, 2, 3, 4, 5)
                ],
            },
        )
        assert r_cont.status_code == 200
        t_cont = r_cont.get_json()["telemetry"]
        assert t_cont["current_state"] == "ROUGH_ROAD_ANALYSIS"
        assert t_cont["should_record_video"] is True
        assert t_cont["suppress_pothole_images"] is True
        print("[PASS] Case C: Continuous vibration entered ROUGH_ROAD_ANALYSIS & triggered 5s video")

        # 5. Case D: Recover to NORMAL after smooth readings for >= 4s
        r_rec = client.post(
            "/api/telemetry/vibration",
            json={
                "vehicle_id": test_vid_id,
                "samples": [
                    {"acceleration": 0.90, "latitude": 12.973, "longitude": 77.596, "timestamp_offset_sec": t}
                    for t in (7, 8, 9, 10, 11, 12)
                ],
            },
        )
        assert r_rec.status_code == 200
        t_rec = r_rec.get_json()["telemetry"]
        assert t_rec["current_state"] == "NORMAL"
        assert t_rec["recovered_to_normal"] is True
        assert t_rec["suppress_pothole_images"] is False
        print("[PASS] Case D: Smooth readings recovered vehicle back to NORMAL mode")

        # 5b. Cooldown prevents immediate re-triggering of video within 30s
        r_cool = client.post(
            "/api/telemetry/vibration",
            json={
                "vehicle_id": test_vid_id,
                "samples": [
                    {"acceleration": 2.2, "latitude": 12.974, "longitude": 77.597, "timestamp_offset_sec": t}
                    for t in (14, 15, 16, 17, 18, 19)
                ],
            },
        )
        assert r_cool.status_code == 200
        t_cool = r_cool.get_json()["telemetry"]
        assert t_cool["current_state"] == "ROUGH_ROAD_ANALYSIS"
        assert t_cool["cooldown_active"] is True
        assert t_cool["should_record_video"] is False
        print("[PASS] Cooldown prevented duplicate video triggers within 30s")

        # 6. Video analysis: smooth paved road + vibration -> NOT classified as off-road
        smooth_mp4 = _write_mp4_bytes(_smooth_road_frame)
        v_smooth = client.post(
            "/api/road-condition/analyze-video",
            data={
                "video": (io.BytesIO(smooth_mp4), "smooth_road.mp4"),
                "vehicle_id": test_vid_id,
                "latitude": "12.974",
                "longitude": "77.597",
                "avg_acceleration": "2.05",
            },
            content_type="multipart/form-data",
        )
        assert v_smooth.status_code == 200
        ev_smooth = v_smooth.get_json()["event"]
        assert ev_smooth["road_condition"] == CONDITION_NORMAL_OTHER_SOURCE
        created_event_ids.append(ev_smooth["id"])
        for key in ("video_url", "preview_image_url"):
            if ev_smooth.get(key):
                created_files.append(BACKEND_DIR / "media" / ev_smooth[key].replace("/api/media/", ""))
        print(f"[PASS] Smooth video classified accurately as: {ev_smooth['road_condition']}")

        # 7. Video analysis: damaged pothole video (dataset/road.jpg frames) -> Rough or damaged road
        road_img = cv2.imread(str(PROJECT_ROOT / "dataset" / "road.jpg"))
        assert road_img is not None
        damaged_mp4 = _write_mp4_bytes(_pothole_video_frame(road_img))
        v_dmg = client.post(
            "/api/road-condition/analyze-video",
            data={
                "video": (io.BytesIO(damaged_mp4), "damaged_road.mp4"),
                "vehicle_id": test_vid_id,
                "latitude": "12.975",
                "longitude": "77.598",
                "avg_acceleration": "2.25",
            },
            content_type="multipart/form-data",
        )
        assert v_dmg.status_code == 200
        ev_dmg = v_dmg.get_json()["event"]
        assert ev_dmg["road_condition"] == CONDITION_ROUGH_DAMAGED
        assert ev_dmg["alert_message"] == POOR_ROAD_ALERT_MESSAGE
        assert ev_dmg["potholes_in_video"] >= 1
        created_event_ids.append(ev_dmg["id"])
        for key in ("video_url", "preview_image_url"):
            if ev_dmg.get(key):
                created_files.append(BACKEND_DIR / "media" / ev_dmg[key].replace("/api/media/", ""))
        print(
            f"[PASS] Damaged road video classified as '{ev_dmg['road_condition']}' "
            f"(potholes={ev_dmg['potholes_in_video']})"
        )

        # 8. Video analysis: unpaved/gravel textured earth clip -> poor off-road/gravel condition
        unpaved_mp4 = _write_mp4_bytes(_unpaved_offroad_frame)
        v_unp = client.post(
            "/api/road-condition/analyze-video",
            data={
                "video": (io.BytesIO(unpaved_mp4), "offroad.mp4"),
                "vehicle_id": test_vid_id,
                "latitude": "12.976",
                "longitude": "77.599",
                "avg_acceleration": "2.15",
            },
            content_type="multipart/form-data",
        )
        assert v_unp.status_code == 200
        ev_unp = v_unp.get_json()["event"]
        assert ev_unp["road_condition"] in {CONDITION_UNPAVED_OFFROAD, CONDITION_GRAVEL_UNEVEN}
        assert ev_unp["alert_message"] == POOR_ROAD_ALERT_MESSAGE
        created_event_ids.append(ev_unp["id"])
        for key in ("video_url", "preview_image_url"):
            if ev_unp.get(key):
                created_files.append(BACKEND_DIR / "media" / ev_unp[key].replace("/api/media/", ""))
        print(f"[PASS] Unpaved clip classified as '{ev_unp['road_condition']}'")

        # 9. Missing video handled gracefully as Unknown road condition
        v_missing = client.post(
            "/api/road-condition/analyze-video",
            data={"vehicle_id": test_vid_id, "avg_acceleration": "2.1"},
            content_type="multipart/form-data",
        )
        assert v_missing.status_code == 200
        ev_missing = v_missing.get_json()["event"]
        assert ev_missing["road_condition"] == CONDITION_UNKNOWN
        assert ev_missing["camera_available"] is False
        created_event_ids.append(ev_missing["id"])
        print("[PASS] Missing video handled gracefully as 'Unknown road condition'")

        # 10. Events & state list endpoints return HTTP 200
        assert client.get("/api/road-condition/events").status_code == 200
        assert client.get(f"/api/road-condition/state?vehicle_id={test_vid_id}").status_code == 200

        # Cleanup test rows & temporary media files
        for eid in created_event_ids:
            ev = db.session.get(RoadConditionEvent, eid)
            if ev:
                db.session.delete(ev)
        vs = db.session.get(VehicleState, test_vid_id)
        if vs:
            db.session.delete(vs)
        db.session.commit()

        for fpath in created_files:
            try:
                fpath.unlink(missing_ok=True)
            except PermissionError:
                pass

        assert Detection.query.count() == baseline_detections
        print("[PASS] Phase 3 cleanup completed; existing detection rows untouched.")


if __name__ == "__main__":
    run_tests()
