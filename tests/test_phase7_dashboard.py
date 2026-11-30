"""Phase 7 verification tests: unified dashboard HTML & all connected API endpoints."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app import app, ensure_schema  # noqa: E402


def run_tests() -> None:
    with app.app_context():
        ensure_schema()
        client = app.test_client()

        # 1. Dashboard serves cleanly and preserves legacy + new sections
        dash_resp = client.get("/dashboard")
        assert dash_resp.status_code == 200
        html = dash_resp.get_data(as_text=True)

        required_ids = [
            "overview",
            "assessment",
            "healthScore",
            "heroScore",
            "detections",
            "vehicles",
            "mapPanel",
            "insightsPanel",
            "liveDetectionPanel",
            "roadConditionPanel",
            "crowdPanel",
            "smsPanel",
            "ambulancePanel",
            "routeMap",
            "imageDetectForm",
            "videoAnalyzeForm",
            "routeForm",
        ]
        for dom_id in required_ids:
            assert f'id="{dom_id}"' in html, f"Dashboard missing #{dom_id}"
        print("[PASS] Dashboard HTML contains all existing KPIs + Sections A through E")

        # 2. All dashboard backend GET endpoints return HTTP 200 JSON
        endpoints = [
            "/api/system-status",
            "/api/final-assessment",
            "/api/road-health",
            "/api/detections",
            "/api/crowd-confirmation",
            "/api/crowd-confirmation/summary",
            "/api/image-analyses",
            "/api/road-condition/events",
            "/api/road-condition/state?vehicle_id=SIM_ROVER_01",
            "/api/sms-alerts",
            "/api/ambulance-routes/presets",
            "/api/ambulance-routes/history",
        ]
        for ep in endpoints:
            resp = client.get(ep)
            assert resp.status_code == 200, f"{ep} returned {resp.status_code}"
            assert resp.is_json, f"{ep} did not return JSON"
        print(f"[PASS] All {len(endpoints)} dashboard API endpoints returned HTTP 200 JSON")

        sys_status = client.get("/api/system-status").get_json()
        assert sys_status["yolo_model_present"] is True
        assert sys_status["mode"] == "SIMULATION"
        print(f"[PASS] System status verified: {sys_status}")


if __name__ == "__main__":
    run_tests()
