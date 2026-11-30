"""Phase 4 verification tests: location-based grouping and crowd confirmation."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app import _crowd_config, app, ensure_schema  # noqa: E402
from extensions import db  # noqa: E402
from models import Detection, PotholeCluster, SmsNotification  # noqa: E402
from services.crowd_service import sync_unassigned_detections  # noqa: E402


def run_tests() -> None:
    created_detection_ids: list[int] = []
    created_cluster_ids: set[int] = set()

    with app.app_context():
        ensure_schema()
        grouped_legacy = sync_unassigned_detections(**_crowd_config())
        print(f"Synced {grouped_legacy} existing unassigned detection row(s) into clusters")

        baseline_detections = Detection.query.count()
        client = app.test_client()

        # Verify summary & crowd-confirmation endpoints work on existing data
        summary_resp = client.get("/api/crowd-confirmation/summary")
        assert summary_resp.status_code == 200
        summary = summary_resp.get_json()
        print("Existing cluster summary:", summary)

        # Verify that (12.9234, 77.5066) reported 4x by ESP32-01 ONLY is PENDING (not confirmed!)
        all_clusters = client.get("/api/crowd-confirmation").get_json()
        esp_only = [
            c
            for c in all_clusters
            if abs(c["latitude"] - 12.9234) < 0.001 and abs(c["longitude"] - 77.5066) < 0.001
        ]
        assert esp_only, "Expected existing ESP32-01 cluster around 12.9234, 77.5066"
        assert esp_only[0]["unique_vehicles"] == 1
        assert esp_only[0]["total_reports"] >= 4
        assert esp_only[0]["confirmation_status"] == "PENDING"
        print(
            "[PASS] Repeated reports from 1 vehicle (ESP32-01) stay PENDING "
            f"(reports={esp_only[0]['total_reports']}, unique_vehicles=1)"
        )

        # Test fresh geographic cluster progression: 1 vehicle -> PENDING, same vehicle again -> STILL PENDING,
        # 2nd distinct vehicle -> PARTIALLY_VERIFIED, 3rd distinct vehicle -> CROWD_CONFIRMED
        test_lat, test_lng = 13.0500, 77.6500

        # 1st report (Vehicle A) -> PENDING
        r1 = client.post(
            "/api/detection",
            json={
                "vehicle_id": "CROWD_VEH_A",
                "latitude": test_lat,
                "longitude": test_lng,
                "acceleration": 2.0,
                "severity": "MEDIUM",
            },
        )
        assert r1.status_code == 200
        j1 = r1.get_json()
        created_detection_ids.append(j1["detection_id"])
        cid = j1["cluster_id"]
        created_cluster_ids.add(cid)
        assert j1["confirmation_status"] == "PENDING"
        assert j1["unique_vehicles"] == 1
        print("[PASS] 1st independent vehicle -> PENDING")

        # Duplicate report from same Vehicle A nearby -> STILL PENDING (1 unique vehicle!)
        r1_dup = client.post(
            "/api/detection",
            json={
                "vehicle_id": "CROWD_VEH_A",
                "latitude": test_lat + 0.00003,
                "longitude": test_lng + 0.00003,
                "acceleration": 2.1,
                "severity": "MEDIUM",
            },
        )
        assert r1_dup.status_code == 200
        j1_dup = r1_dup.get_json()
        created_detection_ids.append(j1_dup["detection_id"])
        assert j1_dup["cluster_id"] == cid
        assert j1_dup["confirmation_status"] == "PENDING"
        assert j1_dup["unique_vehicles"] == 1
        print("[PASS] Same vehicle reporting twice nearby still counts as 1 -> PENDING")

        # 2nd distinct vehicle nearby (~8m away) -> PARTIALLY_VERIFIED
        r2 = client.post(
            "/api/detection",
            json={
                "vehicle_id": "CROWD_VEH_B",
                "latitude": test_lat + 0.00005,
                "longitude": test_lng + 0.00005,
                "acceleration": 2.3,
                "severity": "MEDIUM",
                "ai_confidence": 0.72,
            },
        )
        assert r2.status_code == 200
        j2 = r2.get_json()
        created_detection_ids.append(j2["detection_id"])
        assert j2["cluster_id"] == cid
        assert j2["confirmation_status"] == "PARTIALLY_VERIFIED"
        assert j2["unique_vehicles"] == 2
        print("[PASS] 2nd distinct vehicle grouped into same cluster -> PARTIALLY_VERIFIED")

        # 3rd distinct vehicle nearby (~12m away) -> CROWD_CONFIRMED
        r3 = client.post(
            "/api/detection",
            json={
                "vehicle_id": "CROWD_VEH_C",
                "latitude": test_lat - 0.00006,
                "longitude": test_lng + 0.00006,
                "acceleration": 2.8,
                "severity": "HIGH",
                "ai_confidence": 0.89,
            },
        )
        assert r3.status_code == 200
        j3 = r3.get_json()
        created_detection_ids.append(j3["detection_id"])
        assert j3["cluster_id"] == cid
        assert j3["confirmation_status"] == "CROWD_CONFIRMED"
        assert j3["unique_vehicles"] == 3
        print("[PASS] 3rd distinct vehicle -> CROWD_CONFIRMED (severity escalated to HIGH)")

        # Filtered query checks
        confirmed_only = client.get("/api/crowd-confirmation?status=CROWD_CONFIRMED").get_json()
        assert any(c["cluster_id"] == cid for c in confirmed_only)
        print("[PASS] Status filtering on /api/crowd-confirmation works")

        # Cleanup synthetic test rows
        for cl_id in created_cluster_ids:
            SmsNotification.query.filter_by(cluster_id=cl_id).delete()
        for did in created_detection_ids:
            det = db.session.get(Detection, did)
            if det:
                db.session.delete(det)
        db.session.flush()
        for cl_id in created_cluster_ids:
            cl = db.session.get(PotholeCluster, cl_id)
            if cl:
                db.session.delete(cl)
        db.session.commit()

        assert Detection.query.count() == baseline_detections
        print("[PASS] Phase 4 cleanup completed; existing detections and clusters preserved.")


if __name__ == "__main__":
    run_tests()
