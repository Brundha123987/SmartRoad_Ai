"""Phase 6 verification tests: ambulance route optimization and time-risk trade-off logic."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app import app, ensure_schema, route_optimizer  # noqa: E402
from extensions import db  # noqa: E402
from models import AmbulanceRouteLog, Detection, PotholeCluster  # noqa: E402


def run_tests() -> None:
    created_log_ids: list[int] = []

    with app.app_context():
        ensure_schema()
        baseline_detections = Detection.query.count()
        client = app.test_client()

        # 1. Presets endpoint
        presets_resp = client.get("/api/ambulance-routes/presets")
        assert presets_resp.status_code == 200
        presets_json = presets_resp.get_json()
        assert len(presets_json["presets"]) >= 5
        print(f"[PASS] Presets loaded ({len(presets_json['presets'])} demo places)")

        # 2. Validation check
        bad_resp = client.post("/api/ambulance-routes/optimize", json={"origin": "", "destination": "MG Road"})
        assert bad_resp.status_code == 400

        # 3. Live DB pothole route comparison: RR Nagar -> MG Road starts at (12.9234,77.5066) and passes near (12.9716,77.5946)
        opt_resp = client.post(
            "/api/ambulance-routes/optimize",
            json={"origin": "RR Nagar", "destination": "MG Road", "force_demo": True},
        )
        assert opt_resp.status_code == 200, opt_resp.get_json()
        opt = opt_resp.get_json()
        assert len(opt["routes"]) == 3
        assert opt["log_id"] is not None
        created_log_ids.append(opt["log_id"])

        for rt in opt["routes"]:
            for key in (
                "route_name",
                "distance_km",
                "estimated_time_min",
                "total_potholes",
                "low_potholes",
                "medium_potholes",
                "high_potholes",
                "critical_potholes",
                "risk_penalty",
                "route_cost",
                "road_condition_score",
                "polyline",
            ):
                assert key in rt, f"Missing {key}"

        direct_route = opt["routes"][0]
        assert direct_route["total_potholes"] >= 1, "Expected direct route to detect stored MySQL potholes"
        print(
            f"[PASS] RR Nagar -> MG Road compared 3 routes; recommended='{opt['recommended_route_name']}' "
            f"(Direct route matched {direct_route['total_potholes']} MySQL cluster(s))"
        )
        print(f"       Explanation: {opt['explanation']}")

        # 4. Trade-off Scenario A: 1 minor LOW pothole on direct route -> still keeps faster direct route!
        minor_cluster = PotholeCluster(
            id=9901,
            centroid_latitude=12.9716,
            centroid_longitude=77.5946,
            severity="LOW",
            confirmation_status="PENDING",
            unique_vehicle_count=1,
        )
        res_minor = route_optimizer.optimize_route(
            origin_query="12.9716, 77.5700",
            destination_query="12.9716, 77.6500",
            clusters=[minor_cluster],
            force_demo=True,
            save_log=False,
        )
        assert res_minor["recommended_route_id"] == "route_a"
        print("[PASS] Trade-off A: Minor pothole on fast route does NOT force a slower detour")

        # 5. Trade-off Scenario B: Severe HIGH/CRITICAL hazard on direct route -> recommends bypass!
        severe_clusters = [
            PotholeCluster(
                id=9902,
                centroid_latitude=12.9716,
                centroid_longitude=77.5946,
                severity="CRITICAL",
                confirmation_status="CROWD_CONFIRMED",
                unique_vehicle_count=4,
            ),
            PotholeCluster(
                id=9903,
                centroid_latitude=12.9716,
                centroid_longitude=77.6150,
                severity="HIGH",
                confirmation_status="CROWD_CONFIRMED",
                unique_vehicle_count=3,
            ),
        ]
        res_severe = route_optimizer.optimize_route(
            origin_query="12.9716, 77.5700",
            destination_query="12.9716, 77.6500",
            clusters=severe_clusters,
            force_demo=True,
            save_log=False,
        )
        assert res_severe["recommended_route_id"] != "route_a"
        print(
            f"[PASS] Trade-off B: Severe potholes on direct route triggered safer bypass: "
            f"'{res_severe['recommended_route_name']}'"
        )

        # 6. History endpoint
        hist_resp = client.get("/api/ambulance-routes/history")
        assert hist_resp.status_code == 200
        assert any(item["id"] == created_log_ids[0] for item in hist_resp.get_json())
        print("[PASS] /api/ambulance-routes/history returned logged route recommendation")

        # Cleanup test log
        for lid in created_log_ids:
            row = db.session.get(AmbulanceRouteLog, lid)
            if row:
                db.session.delete(row)
        db.session.commit()

        assert Detection.query.count() == baseline_detections
        print("[PASS] Phase 6 cleanup completed; existing records intact.")


if __name__ == "__main__":
    run_tests()
