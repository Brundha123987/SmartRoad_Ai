"""Phase 5 verification tests: automatic crowd-confirmed SMS alerts, Demo Mode, and deduplication."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app import app, ensure_schema  # noqa: E402
from extensions import db  # noqa: E402
from models import Detection, PotholeCluster, SmsNotification  # noqa: E402


def run_tests() -> None:
    created_detection_ids: list[int] = []
    created_sms_ids: list[int] = []
    cluster_id: int | None = None

    with app.app_context():
        ensure_schema()
        baseline_detections = Detection.query.count()
        client = app.test_client()

        # 1. Gateway status reports safe Demo Mode when Twilio credentials aren't configured
        alerts_resp = client.get("/api/sms-alerts")
        assert alerts_resp.status_code == 200
        alerts_json = alerts_resp.get_json()
        assert alerts_json["gateway"]["demo_mode"] is True
        assert alerts_json["gateway"]["live_enabled"] is False
        print(f"[PASS] SMS gateway reports safe Demo Mode: {alerts_json['gateway']['message']}")

        # 2. Vehicle 1 & 2 -> PENDING / PARTIALLY_VERIFIED -> NO SMS sent yet
        test_lat, test_lng = 13.0900, 77.6900
        r1 = client.post(
            "/api/detection",
            json={
                "vehicle_id": "SMS_TEST_V1",
                "latitude": test_lat,
                "longitude": test_lng,
                "acceleration": 2.1,
                "severity": "MEDIUM",
            },
        ).get_json()
        created_detection_ids.append(r1["detection_id"])
        cluster_id = r1["cluster_id"]
        assert r1["confirmation_status"] == "PENDING"
        assert r1["sms_alert"] is None

        r2 = client.post(
            "/api/detection",
            json={
                "vehicle_id": "SMS_TEST_V2",
                "latitude": test_lat + 0.00004,
                "longitude": test_lng + 0.00004,
                "acceleration": 2.3,
                "severity": "MEDIUM",
            },
        ).get_json()
        created_detection_ids.append(r2["detection_id"])
        assert r2["cluster_id"] == cluster_id
        assert r2["confirmation_status"] == "PARTIALLY_VERIFIED"
        assert r2["sms_alert"] is None
        print("[PASS] No SMS triggered for PENDING (1 vehicle) or PARTIALLY_VERIFIED (2 vehicles)")

        # 3. Vehicle 3 -> CROWD_CONFIRMED -> automatic Demo Mode SMS logged with Maps link
        r3 = client.post(
            "/api/detection",
            json={
                "vehicle_id": "SMS_TEST_V3",
                "latitude": test_lat - 0.00004,
                "longitude": test_lng + 0.00004,
                "acceleration": 2.85,
                "severity": "HIGH",
                "ai_confidence": 0.91,
            },
        ).get_json()
        created_detection_ids.append(r3["detection_id"])
        assert r3["cluster_id"] == cluster_id
        assert r3["confirmation_status"] == "CROWD_CONFIRMED"
        sms = r3["sms_alert"]
        assert sms is not None
        assert sms["status"] == "DEMO_NOT_SENT"
        assert sms["demo_mode"] is True
        assert sms["actually_sent"] is False
        assert "HIGH" in sms["message_body"]
        assert "https://www.google.com/maps?q=" in sms["message_body"]
        assert "3 vehicles" in sms["message_body"]
        created_sms_ids.append(sms["id"])
        print(f"[PASS] Auto-triggered Demo Mode SMS on 3rd vehicle confirmation: {sms['message_body']}")

        # 4. Vehicle 4 at same cluster -> NO duplicate SMS sent!
        r4 = client.post(
            "/api/detection",
            json={
                "vehicle_id": "SMS_TEST_V4",
                "latitude": test_lat,
                "longitude": test_lng,
                "acceleration": 2.7,
                "severity": "HIGH",
            },
        ).get_json()
        created_detection_ids.append(r4["detection_id"])
        assert r4["sms_alert"] is None
        cluster_sms_count = SmsNotification.query.filter_by(cluster_id=cluster_id).count()
        assert cluster_sms_count == 1
        print("[PASS] Duplicate SMS prevented on 4th vehicle report for same cluster")

        # 5. Manual admin test SMS endpoint works
        test_sms_resp = client.post(
            "/api/sms-alerts/test",
            json={"severity": "HIGH", "latitude": 12.9716, "longitude": 77.5946, "confirmations": 3},
        )
        assert test_sms_resp.status_code == 200
        test_sms_json = test_sms_resp.get_json()
        created_sms_ids.append(test_sms_json["notification"]["id"])
        assert test_sms_json["notification"]["status"] == "DEMO_NOT_SENT"
        print("[PASS] /api/sms-alerts/test logged test notification in MySQL")

        # Cleanup synthetic test rows
        for sid in created_sms_ids:
            row = db.session.get(SmsNotification, sid)
            if row:
                db.session.delete(row)
        for did in created_detection_ids:
            det = db.session.get(Detection, did)
            if det:
                db.session.delete(det)
        db.session.flush()
        if cluster_id:
            cl = db.session.get(PotholeCluster, cluster_id)
            if cl:
                db.session.delete(cl)
        db.session.commit()

        assert Detection.query.count() == baseline_detections
        print("[PASS] Phase 5 cleanup completed; existing records intact.")


if __name__ == "__main__":
    run_tests()
