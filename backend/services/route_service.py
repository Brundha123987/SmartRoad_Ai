"""Ambulance route optimization service balancing emergency travel time and pothole severity risk."""

from __future__ import annotations

import json
import logging
import math
import re
from datetime import datetime
from typing import Any

import requests

from extensions import db
from models import AmbulanceRouteLog, PotholeCluster
from services.crowd_service import haversine_meters

logger = logging.getLogger(__name__)

# Built-in location presets (aligned with SmartRoad-AI Bengaluru test coordinates)
DEMO_LOCATIONS: dict[str, tuple[float, float, str]] = {
    "kengeri": (12.9175, 77.4840, "Kengeri"),
    "kengeri hospital": (12.9175, 77.4840, "Kengeri Hospital"),
    "rr nagar": (12.9234, 77.5066, "Rajarajeshwari Nagar"),
    "rajarajeshwari nagar": (12.9234, 77.5066, "Rajarajeshwari Nagar"),
    "mysore road": (12.9450, 77.5350, "Mysore Road"),
    "victoria hospital": (12.9635, 77.5738, "Victoria Hospital"),
    "majestic": (12.9767, 77.5713, "Majestic"),
    "central bengaluru": (12.9716, 77.5946, "Central Bengaluru (MG Road / Cubbon Park)"),
    "st marthas hospital": (12.9716, 77.5946, "St. Martha's / Central Bengaluru"),
    "mg road": (12.9756, 77.6066, "MG Road"),
    "indiranagar": (12.9784, 77.6408, "Indiranagar"),
    "manipal hospital": (12.9585, 77.6488, "Manipal Hospital (HAL Airport Rd)"),
    "whitefield": (12.9698, 77.7499, "Whitefield"),
}

COORD_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$")


def _parse_lat_lng(raw: str) -> tuple[float, float] | None:
    match = COORD_RE.match(raw or "")
    if not match:
        return None
    lat, lng = float(match.group(1)), float(match.group(2))
    if -90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0:
        return lat, lng
    return None


def resolve_location(
    query: str,
    *,
    routing_provider: str = "demo",
    routing_api_key: str = "",
) -> dict[str, Any]:
    """Resolve a 'lat,lng' string, built-in preset name, or geocoded address into coordinates."""
    text = (query or "").strip()
    if not text:
        raise ValueError("Location input cannot be empty.")

    coords = _parse_lat_lng(text)
    if coords is not None:
        return {
            "label": f"{coords[0]:.4f}, {coords[1]:.4f}",
            "latitude": coords[0],
            "longitude": coords[1],
            "resolved_by": "coordinates",
        }

    normalized = re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()
    if normalized in DEMO_LOCATIONS:
        lat, lng, label = DEMO_LOCATIONS[normalized]
        return {
            "label": label,
            "latitude": lat,
            "longitude": lng,
            "resolved_by": "preset",
        }

    for key, (lat, lng, label) in DEMO_LOCATIONS.items():
        if key in normalized or normalized in key:
            return {
                "label": label,
                "latitude": lat,
                "longitude": lng,
                "resolved_by": "preset",
            }

    if routing_provider == "ors" and routing_api_key:
        try:
            resp = requests.get(
                "https://api.openrouteservice.org/geocode/search",
                params={"api_key": routing_api_key, "text": text, "size": 1},
                timeout=6,
            )
            if resp.ok:
                features = resp.json().get("features") or []
                if features:
                    lng, lat = features[0]["geometry"]["coordinates"][:2]
                    label = features[0]["properties"].get("label", text)
                    return {
                        "label": label,
                        "latitude": float(lat),
                        "longitude": float(lng),
                        "resolved_by": "ors_geocode",
                    }
        except requests.RequestException as exc:
            logger.warning("ORS geocoding failed for '%s': %s", text, exc)

    if routing_provider == "osrm":
        try:
            resp = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": text, "format": "json", "limit": 1},
                headers={"User-Agent": "SmartRoad-AI/1.0"},
                timeout=6,
            )
            if resp.ok and resp.json():
                item = resp.json()[0]
                return {
                    "label": item.get("display_name", text),
                    "latitude": float(item["lat"]),
                    "longitude": float(item["lon"]),
                    "resolved_by": "nominatim",
                }
        except requests.RequestException as exc:
            logger.warning("Nominatim geocoding failed for '%s': %s", text, exc)

    preset_names = ", ".join(sorted({v[2] for v in DEMO_LOCATIONS.values()}))
    raise ValueError(
        f"Could not resolve '{text}' in offline/demo mode. Enter coordinates like '12.9716, 77.5946' "
        f"or one of the preset places: {preset_names}"
    )


def _point_to_segment_meters(
    plat: float,
    plng: float,
    alat: float,
    alng: float,
    blat: float,
    blng: float,
) -> float:
    """Shortest distance in meters from point P to segment AB."""
    if alat == blat and alng == blng:
        return haversine_meters(plat, plng, alat, alng)

    cos_lat = max(0.1, math.cos(math.radians((alat + blat) / 2.0)))
    ax, ay = alng * cos_lat, alat
    bx, by = blng * cos_lat, blat
    px, py = plng * cos_lat, plat

    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    t = 0.0 if denom == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    proj_lat = proj_y
    proj_lng = proj_x / cos_lat
    return haversine_meters(plat, plng, proj_lat, proj_lng)


def point_to_polyline_meters(
    plat: float, plng: float, polyline: list[list[float]]
) -> float:
    """Minimum distance in meters from GPS point to a [lat, lng] polyline."""
    if len(polyline) < 2:
        if not polyline:
            return float("inf")
        return haversine_meters(plat, plng, polyline[0][0], polyline[0][1])

    best = float("inf")
    for idx in range(len(polyline) - 1):
        a = polyline[idx]
        b = polyline[idx + 1]
        dist = _point_to_segment_meters(plat, plng, a[0], a[1], b[0], b[1])
        if dist < best:
            best = dist
    return best


def _polyline_distance_km(polyline: list[list[float]]) -> float:
    total_m = 0.0
    for idx in range(len(polyline) - 1):
        a, b = polyline[idx], polyline[idx + 1]
        total_m += haversine_meters(a[0], a[1], b[0], b[1])
    return total_m / 1000.0


def _generate_demo_routes(
    origin: dict[str, Any], destination: dict[str, Any]
) -> list[dict[str, Any]]:
    """Build 3 realistic alternative route corridors in Demo Mode."""
    lat1, lng1 = origin["latitude"], origin["longitude"]
    lat2, lng2 = destination["latitude"], destination["longitude"]

    d_lat = lat2 - lat1
    d_lng = lng2 - lng1
    span = math.hypot(d_lat, d_lng)
    if span < 1e-6:
        # Degenerate same-point guard
        pts = [[lat1, lng1], [lat1 + 0.002, lng1 + 0.002]]
        return [
            {
                "route_id": "route_a",
                "route_name": "Route A — Direct Main Corridor",
                "distance_km": 0.4,
                "estimated_time_min": 2.0,
                "polyline": pts,
            }
        ]

    # Unit perpendicular vector in lat/lng space
    perp_lat = -d_lng / span
    perp_lng = d_lat / span

    def make_arc(offset_fraction: float, steps: int = 18) -> list[list[float]]:
        points: list[list[float]] = []
        for i in range(steps + 1):
            t = i / float(steps)
            bow = math.sin(math.pi * t) * offset_fraction * span
            lat = lat1 + d_lat * t + perp_lat * bow
            lng = lng1 + d_lng * t + perp_lng * bow
            points.append([round(lat, 6), round(lng, 6)])
        return points

    poly_a = make_arc(0.0)
    poly_b = make_arc(0.18)
    poly_c = make_arc(-0.32)

    specs = [
        ("route_a", "Route A — Direct Main Corridor", poly_a, 1.18, 36.0),
        ("route_b", "Route B — Arterial Bypass", poly_b, 1.24, 35.0),
        ("route_c", "Route C — Outer Ring Detour", poly_c, 1.32, 33.0),
    ]

    routes = []
    for route_id, name, poly, road_factor, avg_kmh in specs:
        dist_km = round(max(0.5, _polyline_distance_km(poly) * road_factor), 2)
        time_min = round(max(2.0, (dist_km / avg_kmh) * 60.0), 1)
        routes.append(
            {
                "route_id": route_id,
                "route_name": name,
                "distance_km": dist_km,
                "estimated_time_min": time_min,
                "polyline": poly,
            }
        )
    return routes


def _fetch_live_routes(
    origin: dict[str, Any],
    destination: dict[str, Any],
    *,
    routing_provider: str,
    routing_api_key: str,
) -> tuple[list[dict[str, Any]] | None, str, str | None]:
    """Attempt live routing via ORS or OSRM; return (routes, mode_used, note)."""
    lat1, lng1 = origin["latitude"], origin["longitude"]
    lat2, lng2 = destination["latitude"], destination["longitude"]

    if routing_provider == "ors" and routing_api_key:
        try:
            resp = requests.post(
                "https://api.openrouteservice.org/v2/directions/driving-car/geojson",
                headers={"Authorization": routing_api_key, "Content-Type": "application/json"},
                json={
                    "coordinates": [[lng1, lat1], [lng2, lat2]],
                    "alternative_routes": {
                        "target_count": 3,
                        "share_factor": 0.6,
                        "weight_factor": 1.6,
                    },
                },
                timeout=8,
            )
            if resp.ok:
                features = resp.json().get("features") or []
                parsed = []
                for idx, feat in enumerate(features[:3]):
                    summary = feat["properties"]["summary"]
                    coords = [[round(pt[1], 6), round(pt[0], 6)] for pt in feat["geometry"]["coordinates"]]
                    parsed.append(
                        {
                            "route_id": f"ors_{idx + 1}",
                            "route_name": f"Route {chr(65 + idx)} — OpenRouteService",
                            "distance_km": round(summary["distance"] / 1000.0, 2),
                            "estimated_time_min": round(summary["duration"] / 60.0, 1),
                            "polyline": coords,
                        }
                    )
                if parsed:
                    return parsed, "ors_live", None
            logger.warning("ORS returned %s: %s", resp.status_code, resp.text[:200])
        except requests.RequestException as exc:
            logger.warning("ORS directions failed: %s", exc)

    if routing_provider == "osrm":
        try:
            url = (
                f"https://router.project-osrm.org/route/v1/driving/"
                f"{lng1},{lat1};{lng2},{lat2}"
            )
            resp = requests.get(
                url,
                params={"alternatives": "true", "overview": "full", "geometries": "geojson"},
                timeout=8,
            )
            if resp.ok:
                raw_routes = resp.json().get("routes") or []
                parsed = []
                for idx, rt in enumerate(raw_routes[:3]):
                    coords = [[round(pt[1], 6), round(pt[0], 6)] for pt in rt["geometry"]["coordinates"]]
                    parsed.append(
                        {
                            "route_id": f"osrm_{idx + 1}",
                            "route_name": f"Route {chr(65 + idx)} — OSRM Alternative",
                            "distance_km": round(rt["distance"] / 1000.0, 2),
                            "estimated_time_min": round(rt["duration"] / 60.0, 1),
                            "polyline": coords,
                        }
                    )
                if parsed:
                    return parsed, "osrm_live", None
        except requests.RequestException as exc:
            logger.warning("OSRM routing failed: %s", exc)

    return None, "demo", (
        "Demo routing mode active (configure ROUTING_PROVIDER=ors and ROUTING_API_KEY in .env for live turn-by-turn routing)."
    )


class AmbulanceRouteOptimizer:
    """Evaluates alternative ambulance routes against MySQL pothole clusters."""

    def __init__(
        self,
        *,
        routing_provider: str = "demo",
        routing_api_key: str = "",
        corridor_meters: float = 150.0,
        weights: dict[str, float] | None = None,
        confirmed_multiplier: float = 1.25,
    ):
        self.routing_provider = routing_provider
        self.routing_api_key = routing_api_key
        self.corridor_meters = corridor_meters
        self.weights = weights or {
            "LOW": 0.5,
            "MEDIUM": 1.5,
            "HIGH": 3.5,
            "CRITICAL": 7.0,
        }
        self.confirmed_multiplier = confirmed_multiplier

    def optimize_route(
        self,
        *,
        origin_query: str,
        destination_query: str,
        clusters: list[PotholeCluster] | None = None,
        force_demo: bool = False,
        save_log: bool = True,
    ) -> dict[str, Any]:
        origin = resolve_location(
            origin_query,
            routing_provider="demo" if force_demo else self.routing_provider,
            routing_api_key="" if force_demo else self.routing_api_key,
        )
        destination = resolve_location(
            destination_query,
            routing_provider="demo" if force_demo else self.routing_provider,
            routing_api_key="" if force_demo else self.routing_api_key,
        )

        if force_demo or self.routing_provider == "demo":
            routes = _generate_demo_routes(origin, destination)
            routing_mode = "demo"
            routing_note = (
                "Demo routing mode active using simulated alternative road corridors and real MySQL pothole records."
            )
        else:
            live_routes, routing_mode, routing_note = _fetch_live_routes(
                origin,
                destination,
                routing_provider=self.routing_provider,
                routing_api_key=self.routing_api_key,
            )
            routes = live_routes if live_routes else _generate_demo_routes(origin, destination)

        pothole_clusters = (
            clusters if clusters is not None else PotholeCluster.query.all()
        )

        evaluated_routes: list[dict[str, Any]] = []
        for rt in routes:
            evaluated_routes.append(self._score_route(rt, pothole_clusters))

        # Rank routes by Route Cost = Estimated Travel Time + Pothole Risk Penalty
        by_cost = sorted(
            evaluated_routes,
            key=lambda r: (r["route_cost"], r["estimated_time_min"]),
        )
        recommended = by_cost[0]
        fastest = min(evaluated_routes, key=lambda r: r["estimated_time_min"])
        smoothest = max(
            evaluated_routes,
            key=lambda r: (r["road_condition_score"], -r["estimated_time_min"]),
        )

        for rt in evaluated_routes:
            rt["is_recommended"] = rt["route_id"] == recommended["route_id"]
            if rt["is_recommended"]:
                rt["recommendation_label"] = "RECOMMENDED"
            elif rt["route_id"] == fastest["route_id"] and rt["high_potholes"] + rt["critical_potholes"] > 0:
                rt["recommendation_label"] = "FASTEST (HIGHER RISK)"
            elif rt["route_id"] == smoothest["route_id"]:
                rt["recommendation_label"] = "SMOOTHEST (LONGER TIME)"
            else:
                rt["recommendation_label"] = "ALTERNATIVE"

        explanation = self._build_tradeoff_explanation(
            recommended=recommended,
            fastest=fastest,
            smoothest=smoothest,
        )

        log_id = None
        if save_log:
            log_row = AmbulanceRouteLog(
                origin_label=origin["label"],
                destination_label=destination["label"],
                origin_latitude=origin["latitude"],
                origin_longitude=origin["longitude"],
                destination_latitude=destination["latitude"],
                destination_longitude=destination["longitude"],
                routing_mode=routing_mode,
                recommended_route_name=recommended["route_name"],
                recommended_travel_min=recommended["estimated_time_min"],
                recommended_risk_penalty=recommended["risk_penalty"],
                recommended_cost=recommended["route_cost"],
                explanation=explanation,
                comparison_json=json.dumps(
                    [
                        {k: v for k, v in r.items() if k != "polyline"}
                        for r in evaluated_routes
                    ]
                ),
                created_at=datetime.utcnow(),
            )
            db.session.add(log_row)
            db.session.commit()
            log_id = log_row.id

        return {
            "status": "success",
            "log_id": log_id,
            "routing_mode": routing_mode,
            "routing_note": routing_note,
            "origin": origin,
            "destination": destination,
            "corridor_meters": self.corridor_meters,
            "weights": self.weights,
            "recommended_route_id": recommended["route_id"],
            "recommended_route_name": recommended["route_name"],
            "explanation": explanation,
            "routes": evaluated_routes,
        }

    def _score_route(
        self, route: dict[str, Any], clusters: list[PotholeCluster]
    ) -> dict[str, Any]:
        counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        matched_potholes: list[dict[str, Any]] = []
        risk_penalty = 0.0

        polyline = route["polyline"]
        for cluster in clusters:
            dist_m = point_to_polyline_meters(
                cluster.centroid_latitude, cluster.centroid_longitude, polyline
            )
            if dist_m <= self.corridor_meters:
                sev = str(cluster.severity or "LOW").upper()
                if sev not in counts:
                    sev = "LOW"
                counts[sev] += 1

                base_w = float(self.weights.get(sev, 0.5))
                mult = (
                    self.confirmed_multiplier
                    if cluster.confirmation_status == "CROWD_CONFIRMED"
                    else 1.0
                )
                penalty = round(base_w * mult, 2)
                risk_penalty += penalty

                matched_potholes.append(
                    {
                        "cluster_id": cluster.id,
                        "latitude": cluster.centroid_latitude,
                        "longitude": cluster.centroid_longitude,
                        "severity": sev,
                        "confirmation_status": cluster.confirmation_status,
                        "unique_vehicles": cluster.unique_vehicle_count,
                        "distance_to_route_m": round(dist_m, 1),
                        "penalty_contribution": penalty,
                    }
                )

        risk_penalty = round(risk_penalty, 2)
        est_time = float(route["estimated_time_min"])
        route_cost = round(est_time + risk_penalty, 2)
        road_condition_score = max(0.0, round(100.0 - min(100.0, risk_penalty * 5.0), 1))

        return {
            "route_id": route["route_id"],
            "route_name": route["route_name"],
            "distance_km": route["distance_km"],
            "estimated_time_min": est_time,
            "total_potholes": sum(counts.values()),
            "low_potholes": counts["LOW"],
            "medium_potholes": counts["MEDIUM"],
            "high_potholes": counts["HIGH"],
            "critical_potholes": counts["CRITICAL"],
            "risk_penalty": risk_penalty,
            "route_cost": route_cost,
            "road_condition_score": road_condition_score,
            "polyline": polyline,
            "matched_potholes": matched_potholes,
            "is_recommended": False,
            "recommendation_label": "ALTERNATIVE",
        }

    @staticmethod
    def _build_tradeoff_explanation(
        *,
        recommended: dict[str, Any],
        fastest: dict[str, Any],
        smoothest: dict[str, Any],
    ) -> str:
        parts = [
            f"Recommended '{recommended['route_name']}' (Route Cost {recommended['route_cost']:.1f} = "
            f"{recommended['estimated_time_min']:.1f} min travel + {recommended['risk_penalty']:.1f} pothole risk penalty, "
            f"Road Score {recommended['road_condition_score']:.0f}/100, {recommended['total_potholes']} pothole(s))."
        ]

        if recommended["route_id"] == fastest["route_id"] and recommended["total_potholes"] > 0:
            if smoothest["route_id"] != recommended["route_id"]:
                extra_min = round(
                    smoothest["estimated_time_min"] - recommended["estimated_time_min"], 1
                )
                parts.append(
                    f"Even though '{smoothest['route_name']}' has fewer/lower-risk potholes "
                    f"(Score {smoothest['road_condition_score']:.0f}/100), it adds +{extra_min} min to emergency travel time; "
                    f"the fastest route remains better overall for ambulance response."
                )
        elif recommended["route_id"] != fastest["route_id"]:
            extra_min = round(
                recommended["estimated_time_min"] - fastest["estimated_time_min"], 1
            )
            parts.append(
                f"Takes +{extra_min} min longer than '{fastest['route_name']}' "
                f"({fastest['estimated_time_min']:.1f} min), but avoids {fastest['high_potholes']} high and "
                f"{fastest['critical_potholes']} critical pothole(s) (risk penalty {fastest['risk_penalty']:.1f} vs. {recommended['risk_penalty']:.1f})."
            )
        else:
            parts.append("This route is both the fastest and cleanest path with minimal pothole risk.")

        return " ".join(parts)
