"""Location-based pothole clustering and crowd confirmation service."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from typing import Any

from extensions import db
from models import Detection, PotholeCluster

SEVERITY_RANK = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in meters between two GPS points."""
    radius = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    return 2.0 * radius * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def _is_valid_gps(lat: float | None, lng: float | None) -> bool:
    if lat is None or lng is None:
        return False
    if not (math.isfinite(lat) and math.isfinite(lng)):
        return False
    if abs(lat) > 90.0 or abs(lng) > 180.0:
        return False
    if lat == 0.0 and lng == 0.0:
        return False
    return True


def classify_confirmation_status(
    unique_vehicle_count: int,
    partial_threshold: int = 2,
    confirmed_threshold: int = 3,
) -> str:
    """Determine crowd confirmation status from distinct reporting vehicle count."""
    if unique_vehicle_count >= confirmed_threshold:
        return "CROWD_CONFIRMED"
    if unique_vehicle_count >= partial_threshold:
        return "PARTIALLY_VERIFIED"
    return "PENDING"


def _recalculate_cluster(
    cluster: PotholeCluster,
    partial_threshold: int,
    confirmed_threshold: int,
) -> bool:
    """Recompute cluster metrics from its member detections. Returns True if newly CROWD_CONFIRMED."""
    previous_status = cluster.confirmation_status
    members = (
        Detection.query.filter(Detection.cluster_id == cluster.id)
        .order_by(Detection.detected_at.asc(), Detection.id.asc())
        .all()
    )

    if not members:
        return False

    valid_coords = [
        (d.latitude, d.longitude) for d in members if _is_valid_gps(d.latitude, d.longitude)
    ]
    if valid_coords:
        cluster.centroid_latitude = round(
            sum(lat for lat, _ in valid_coords) / len(valid_coords), 6
        )
        cluster.centroid_longitude = round(
            sum(lng for _, lng in valid_coords) / len(valid_coords), 6
        )

    distinct_vehicles = sorted({str(d.vehicle_id).strip() for d in members if d.vehicle_id})
    methods = sorted({str(d.detection_method or "VIBRATION").upper() for d in members})
    confidences = [float(d.ai_confidence) for d in members if d.ai_confidence is not None]

    highest_sev = "LOW"
    for d in members:
        sev = str(d.severity or "LOW").upper()
        if SEVERITY_RANK.get(sev, 0) > SEVERITY_RANK.get(highest_sev, 0):
            highest_sev = sev

    timestamps = [d.detected_at for d in members if d.detected_at is not None]

    cluster.unique_vehicle_count = len(distinct_vehicles)
    cluster.total_reports = len(members)
    cluster.vehicles_json = json.dumps(distinct_vehicles)
    cluster.detection_methods_json = json.dumps(methods)
    cluster.severity = highest_sev
    cluster.max_ai_confidence = round(max(confidences), 4) if confidences else None
    cluster.avg_ai_confidence = (
        round(sum(confidences) / len(confidences), 4) if confidences else None
    )
    if timestamps:
        cluster.first_detected_at = min(timestamps)
        cluster.last_detected_at = max(timestamps)
    cluster.confirmation_status = classify_confirmation_status(
        cluster.unique_vehicle_count,
        partial_threshold=partial_threshold,
        confirmed_threshold=confirmed_threshold,
    )
    cluster.updated_at = datetime.utcnow()

    return (
        previous_status != "CROWD_CONFIRMED"
        and cluster.confirmation_status == "CROWD_CONFIRMED"
    )


def assign_detection_to_cluster(
    detection: Detection,
    *,
    radius_meters: float = 25.0,
    partial_threshold: int = 2,
    confirmed_threshold: int = 3,
    time_window_hours: float = 720.0,
) -> tuple[PotholeCluster | None, bool]:
    """Attach a Detection to a nearby PotholeCluster (or create one) and update confirmation status."""
    if not _is_valid_gps(detection.latitude, detection.longitude):
        return None, False

    cluster: PotholeCluster | None = None
    if detection.cluster_id is not None:
        cluster = db.session.get(PotholeCluster, detection.cluster_id)

    if cluster is None:
        # Rough bounding-box filter (~1 deg lat ~ 111 km) before exact Haversine
        deg_margin = max(0.0005, (radius_meters / 111000.0) * 2.5)
        query = PotholeCluster.query.filter(
            PotholeCluster.centroid_latitude.between(
                detection.latitude - deg_margin, detection.latitude + deg_margin
            ),
            PotholeCluster.centroid_longitude.between(
                detection.longitude - deg_margin, detection.longitude + deg_margin
            ),
        )
        if time_window_hours > 0 and detection.detected_at is not None:
            cutoff = detection.detected_at - timedelta(hours=time_window_hours)
            query = query.filter(PotholeCluster.last_detected_at >= cutoff)

        best_dist = float("inf")
        for candidate in query.all():
            dist = haversine_meters(
                detection.latitude,
                detection.longitude,
                candidate.centroid_latitude,
                candidate.centroid_longitude,
            )
            if dist <= radius_meters and dist < best_dist:
                best_dist = dist
                cluster = candidate

    if cluster is None:
        cluster = PotholeCluster(
            centroid_latitude=round(float(detection.latitude), 6),
            centroid_longitude=round(float(detection.longitude), 6),
            severity=str(detection.severity or "LOW").upper(),
            confirmation_status="PENDING",
            unique_vehicle_count=1,
            total_reports=1,
            first_detected_at=detection.detected_at or datetime.utcnow(),
            last_detected_at=detection.detected_at or datetime.utcnow(),
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        db.session.add(cluster)
        db.session.flush()
        # Start as PENDING before recalculation so 1st vehicle never triggers became_confirmed unless threshold==1
        cluster.confirmation_status = "__NEW__"

    detection.cluster_id = cluster.id
    db.session.flush()

    became_confirmed = _recalculate_cluster(
        cluster,
        partial_threshold=partial_threshold,
        confirmed_threshold=confirmed_threshold,
    )
    db.session.commit()
    return cluster, became_confirmed


def sync_unassigned_detections(
    *,
    radius_meters: float = 25.0,
    partial_threshold: int = 2,
    confirmed_threshold: int = 3,
    time_window_hours: float = 720.0,
) -> int:
    """Group any Detection rows that do not yet have a cluster_id."""
    unassigned = (
        Detection.query.filter(Detection.cluster_id.is_(None))
        .order_by(Detection.detected_at.asc(), Detection.id.asc())
        .all()
    )
    count = 0
    for det in unassigned:
        cluster, _ = assign_detection_to_cluster(
            det,
            radius_meters=radius_meters,
            partial_threshold=partial_threshold,
            confirmed_threshold=confirmed_threshold,
            time_window_hours=time_window_hours,
        )
        if cluster is not None:
            count += 1
    return count


def rebuild_all_clusters(
    *,
    radius_meters: float = 25.0,
    partial_threshold: int = 2,
    confirmed_threshold: int = 3,
    time_window_hours: float = 720.0,
) -> int:
    """Rebuild all pothole clusters from scratch across all detections."""
    Detection.query.update({Detection.cluster_id: None})
    PotholeCluster.query.delete()
    db.session.commit()
    return sync_unassigned_detections(
        radius_meters=radius_meters,
        partial_threshold=partial_threshold,
        confirmed_threshold=confirmed_threshold,
        time_window_hours=time_window_hours,
    )


def serialize_cluster(cluster: PotholeCluster) -> dict[str, Any]:
    vehicles = json.loads(cluster.vehicles_json) if cluster.vehicles_json else []
    methods = (
        json.loads(cluster.detection_methods_json)
        if cluster.detection_methods_json
        else []
    )
    return {
        "cluster_id": cluster.id,
        "latitude": cluster.centroid_latitude,
        "longitude": cluster.centroid_longitude,
        "unique_vehicles": cluster.unique_vehicle_count,
        "total_reports": cluster.total_reports,
        "vehicles": vehicles,
        "severity": cluster.severity,
        "max_ai_confidence": cluster.max_ai_confidence,
        "avg_ai_confidence": cluster.avg_ai_confidence,
        "detection_methods": methods,
        "confirmation_status": cluster.confirmation_status,
        "confirmation": cluster.confirmation_status,
        "sms_sent": bool(cluster.sms_sent),
        "sms_sent_at": cluster.sms_sent_at.isoformat() if cluster.sms_sent_at else None,
        "first_detected_at": (
            cluster.first_detected_at.isoformat() if cluster.first_detected_at else None
        ),
        "last_detected_at": (
            cluster.last_detected_at.isoformat() if cluster.last_detected_at else None
        ),
        "google_maps_url": f"https://www.google.com/maps?q={cluster.centroid_latitude},{cluster.centroid_longitude}",
    }


def get_crowd_summary() -> dict[str, int]:
    """Return counts of clusters in each crowd confirmation tier."""
    clusters = PotholeCluster.query.all()
    counts = {
        "total_clusters": len(clusters),
        "pending": 0,
        "partially_verified": 0,
        "crowd_confirmed": 0,
    }
    for c in clusters:
        if c.confirmation_status == "CROWD_CONFIRMED":
            counts["crowd_confirmed"] += 1
        elif c.confirmation_status == "PARTIALLY_VERIFIED":
            counts["partially_verified"] += 1
        else:
            counts["pending"] += 1
    return counts
