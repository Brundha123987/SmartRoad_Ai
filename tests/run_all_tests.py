"""Phase 8 unified end-to-end test suite for SmartRoad-AI."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable

TEST_MODULES = [
    ("Phase 2 — YOLOv12 Image & IoT Vibration-Capture", "tests/test_phase2_image_detection.py"),
    ("Phase 3 — Continuous Vibration & 5s Video Analysis", "tests/test_phase3_rough_road.py"),
    ("Phase 4 — Database & Crowd Confirmation", "tests/test_phase4_crowd_confirmation.py"),
    ("Phase 5 — SMS Notifications & Demo Mode", "tests/test_phase5_sms_alerts.py"),
    ("Phase 6 — Ambulance Route Optimization", "tests/test_phase6_ambulance_routes.py"),
    ("Phase 7 — Unified Dashboard & API Integration", "tests/test_phase7_dashboard.py"),
]


def run_live_http_smoke() -> None:
    """Start Flask backend on a test port, probe real HTTP endpoints, then terminate cleanly."""
    print("\n=== Live HTTP Server Smoke Check (Port 5055) ===")
    import os

    env = os.environ.copy()
    env["PORT"] = "5055"
    env["FLASK_DEBUG"] = "false"

    proc = subprocess.Popen(
        [PYTHON_EXE, "backend/app.py"],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        base = "http://127.0.0.1:5055"
        ready = False
        for _ in range(30):
            try:
                r = requests.get(f"{base}/", timeout=2)
                if r.status_code == 200:
                    ready = True
                    break
            except requests.RequestException:
                time.sleep(0.5)

        assert ready, "Flask server failed to start on port 5055"
        assert requests.get(f"{base}/dashboard", timeout=5).status_code == 200
        assert requests.get(f"{base}/api/system-status", timeout=5).json()["yolo_model_present"] is True
        assert requests.get(f"{base}/api/road-health", timeout=5).status_code == 200
        assert requests.get(f"{base}/api/final-assessment", timeout=5).status_code == 200
        assert requests.get(f"{base}/api/detections", timeout=5).status_code == 200
        assert requests.get(f"{base}/api/crowd-confirmation/summary", timeout=5).status_code == 200
        assert requests.get(f"{base}/api/sms-alerts", timeout=5).status_code == 200
        route_resp = requests.post(
            f"{base}/api/ambulance-routes/optimize",
            json={"origin": "RR Nagar", "destination": "MG Road", "save_log": False},
            timeout=5,
        )
        assert route_resp.status_code == 200 and len(route_resp.json()["routes"]) == 3
        print("[PASS] Live Flask HTTP server responded 200 on all core + Phase 2-7 routes")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    for label, script_rel in TEST_MODULES:
        print(f"\n=== Running {label} ===")
        res = subprocess.run(
            [PYTHON_EXE, script_rel],
            cwd=str(PROJECT_ROOT),
            check=False,
        )
        if res.returncode != 0:
            raise SystemExit(f"FAILED: {script_rel} exited with {res.returncode}")

    run_live_http_smoke()
    print("\nALL PHASE 8 END-TO-END CHECKS PASSED!")


if __name__ == "__main__":
    main()
