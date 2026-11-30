"""Detection persistence and vibration/camera deduplication logic."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

from extensions import db
from models import Detection, ImageAnalysis
from services.crowd_service import (
    SEVERITY_RANK,
    assign_detection_to_cluster,
    haversine_meters,
)


def _max_severity(sev_a: str | None, sev_b: str | None) -> str:
    a = (sev_a or "LOW").upper()
    b = (sev_b or "LOW").upper()
    return a if SEVERITY_RANK.get(a, 0) >= SEVERITY_RANK.get(b, 0) else b


def acceleration_to_severity(acceleration: float) -> str:
    """Map MPU6050 vibration acceleration (g) to road-impact severity."""
    if acceleration >= 2.5:
        return "HIGH"
    if acceleration >= 1.8:
        return "MEDIUM"
    return "LOW"


def _find_recent_match(
    vehicle_id: str,
    latitude: float,
    longitude: float,
    methods: tuple[str, ...],
    window_seconds: int,
    distance_meters: float,
) -> Detection | None:
    """Find a recent detection by the same vehicle near the same GPS coordinate."""
    cutoff = datetime.utcnow() - timedelta(seconds=window_seconds)
    candidates = (
        Detection.query.filter(
            Detection.vehicle_id == vehicle_id,
            Detection.detected_at >= cutoff,
            Detection.detection_method.in_(methods),
        )
        .order_by(Detection.detected_at.desc())
        .all()
    )
    for row in candidates:
        if row.latitude is None or row.longitude is None:
            continue
        if haversine_meters(latitude, longitude, row.latitude, row.longitude) <= distance_meters:
            return row
    return None


def record_vibration_detection(
    payload: dict[str, Any],
    dedup_window_seconds: int,
    dedup_distance_meters: float,
    crowd_config: dict[str, Any] | None = None,
) -> tuple[Detection, bool, dict[str, Any]]:
    """Store a vibration (or custom) detection, merging with a nearby recent CAMERA hit if present."""
    vehicle_id = str(payload["vehicle_id"]).strip()
    latitude = float(payload["latitude"])
    longitude = float(payload["longitude"])
    acceleration = float(payload["acceleration"])
    severity = str(payload["severity"]).upper()
    ai_confidence = payload.get("ai_confidence")
    method = str(payload.get("detection_method") or "VIBRATION").upper()
    cfg = crowd_config or {}

    # If a camera-only detection just spotted this same pothole, merge into BOTH instead of duplicating.
    if method == "VIBRATION":
        match = _find_recent_match(
            vehicle_id=vehicle_id,
            latitude=latitude,
            longitude=longitude,
            methods=("CAMERA",),
            window_seconds=dedup_window_seconds,
            distance_meters=dedup_distance_meters,
        )
        if match is not None:
            match.detection_method = "BOTH"
            match.acceleration = max(float(match.acceleration or 0.0), acceleration)
            match.severity = _max_severity(match.severity, severity)
            if ai_confidence is not None and match.ai_confidence is None:
                match.ai_confidence = float(ai_confidence)
            match.status_label = "Pothole Confirmed (Vibration + Camera)"
            db.session.commit()
            cluster, became_confirmed = assign_detection_to_cluster(match, **cfg)
            return match, True, {"cluster": cluster, "became_confirmed": became_confirmed}

    detection = Detection(
        vehicle_id=vehicle_id,
        latitude=latitude,
        longitude=longitude,
        acceleration=acceleration,
        severity=severity,
        ai_confidence=float(ai_confidence) if ai_confidence is not None else None,
        detected_at=datetime.utcnow(),
        detection_method=method,
        status_label="Pothole Detected",
    )
    db.session.add(detection)
    db.session.commit()
    cluster, became_confirmed = assign_detection_to_cluster(detection, **cfg)
    return detection, False, {"cluster": cluster, "became_confirmed": became_confirmed}


def save_image_analysis_and_pothole(
    *,
    vehicle_id: str,
    source_mode: str,
    latitude: float | None,
    longitude: float | None,
    acceleration: float,
    original_rel_path: str,
    annotated_rel_path: str,
    yolo_result: dict[str, Any],
    dedup_window_seconds: int,
    dedup_distance_meters: float,
    crowd_config: dict[str, Any] | None = None,
) -> tuple[ImageAnalysis, Detection | None, bool, dict[str, Any]]:
    """Persist YOLOv12 image analysis and insert/merge a pothole record when D40 is detected."""
    pothole_detected = bool(yolo_result["pothole_detected"])
    pothole_boxes = yolo_result["potholes"]
    max_confidence = yolo_result["max_confidence"]
    ai_severity = yolo_result["severity"]
    status_label = yolo_result["status_label"]

    linked_detection: Detection | None = None
    deduplicated = False

    if pothole_detected:
        lat = float(latitude) if latitude is not None else 0.0
        lng = float(longitude) if longitude is not None else 0.0
        has_gps = latitude is not None and longitude is not None and not (lat == 0.0 and lng == 0.0)

        # 1. Check for a recent VIBRATION event at the same spot to merge -> BOTH (no double count).
        if has_gps:
            vib_match = _find_recent_match(
                vehicle_id=vehicle_id,
                latitude=lat,
                longitude=lng,
                methods=("VIBRATION", "BOTH"),
                window_seconds=dedup_window_seconds,
                distance_meters=dedup_distance_meters,
            )
            if vib_match is not None:
                vib_match.detection_method = "BOTH"
                vib_match.ai_confidence = max(
                    float(vib_match.ai_confidence or 0.0), float(max_confidence or 0.0)
                )
                vib_match.severity = _max_severity(vib_match.severity, ai_severity)
                vib_match.image_path = original_rel_path
                vib_match.annotated_image_path = annotated_rel_path
                vib_match.bbox_json = json.dumps(pothole_boxes)
                vib_match.status_label = "Pothole Confirmed (Vibration + Camera)"
                linked_detection = vib_match
                deduplicated = True

        # 2. For continuous camera-stream frames, avoid duplicating an already-logged CAMERA hit.
        if linked_detection is None and has_gps and source_mode == "camera":
            cam_match = _find_recent_match(
                vehicle_id=vehicle_id,
                latitude=lat,
                longitude=lng,
                methods=("CAMERA",),
                window_seconds=dedup_window_seconds,
                distance_meters=dedup_distance_meters,
            )
            if cam_match is not None:
                cam_match.ai_confidence = max(
                    float(cam_match.ai_confidence or 0.0), float(max_confidence or 0.0)
                )
                cam_match.severity = _max_severity(cam_match.severity, ai_severity)
                cam_match.image_path = original_rel_path
                cam_match.annotated_image_path = annotated_rel_path
                cam_match.bbox_json = json.dumps(pothole_boxes)
                linked_detection = cam_match
                deduplicated = True

        # 3. Otherwise record a new CAMERA pothole (e.g., beside vehicle path with 0 vibration).
        if linked_detection is None:
            method = "BOTH" if acceleration > 0 else "CAMERA"
            linked_detection = Detection(
                vehicle_id=vehicle_id,
                latitude=lat,
                longitude=lng,
                acceleration=float(acceleration),
                severity=ai_severity or "LOW",
                ai_confidence=max_confidence,
                detected_at=datetime.utcnow(),
                detection_method=method,
                image_path=original_rel_path,
                annotated_image_path=annotated_rel_path,
                bbox_json=json.dumps(pothole_boxes),
                status_label="Pothole Detected (Camera)" if method == "CAMERA" else "Pothole Detected (Vibration + Camera)",
            )
            db.session.add(linked_detection)
            db.session.flush()

    analysis = ImageAnalysis(
        vehicle_id=vehicle_id,
        source_mode=source_mode,
        latitude=latitude,
        longitude=longitude,
        pothole_detected=pothole_detected,
        pothole_count=int(yolo_result["pothole_count"]),
        max_confidence=max_confidence,
        severity=ai_severity,
        status_label=status_label,
        original_image_path=original_rel_path,
        annotated_image_path=annotated_rel_path,
        detections_json=json.dumps(
            {
                "potholes": yolo_result["potholes"],
                "other_road_damages": yolo_result["other_road_damages"],
            }
        ),
        linked_detection_id=linked_detection.id if linked_detection else None,
        created_at=datetime.utcnow(),
    )
    db.session.add(analysis)
    db.session.commit()

    crowd_info = {"cluster": None, "became_confirmed": False}
    if linked_detection is not None:
        cluster, became_confirmed = assign_detection_to_cluster(
            linked_detection, **(crowd_config or {})
        )
        crowd_info = {"cluster": cluster, "became_confirmed": became_confirmed}

    return analysis, linked_detection, deduplicated, crowd_info


def process_vibration_triggered_capture(
    *,
    vehicle_id: str,
    latitude: float,
    longitude: float,
    acceleration: float,
    explicit_severity: str | None,
    original_rel_path: str,
    annotated_rel_path: str,
    yolo_result: dict[str, Any],
    dedup_window_seconds: int,
    dedup_distance_meters: float,
    crowd_config: dict[str, Any] | None = None,
) -> tuple[ImageAnalysis, Detection | None, bool, bool, dict[str, Any]]:
    """IoT flow: vibration triggered camera -> only proceed with Detection if YOLOv12 confirms pothole."""
    pothole_detected = bool(yolo_result["pothole_detected"])
    pothole_boxes = yolo_result["potholes"]
    max_confidence = yolo_result["max_confidence"]
    ai_severity = yolo_result["severity"]

    linked_detection: Detection | None = None
    deduplicated = False
    proceed = pothole_detected

    if pothole_detected:
        vib_severity = (
            explicit_severity.upper()
            if explicit_severity
            else acceleration_to_severity(acceleration)
        )
        combined_severity = _max_severity(vib_severity, ai_severity)
        status_label = "Pothole Confirmed (Vibration + Camera)"

        existing = _find_recent_match(
            vehicle_id=vehicle_id,
            latitude=latitude,
            longitude=longitude,
            methods=("VIBRATION", "CAMERA", "BOTH"),
            window_seconds=dedup_window_seconds,
            distance_meters=dedup_distance_meters,
        )
        if existing is not None:
            existing.detection_method = "BOTH"
            existing.acceleration = max(float(existing.acceleration or 0.0), float(acceleration))
            existing.ai_confidence = max(
                float(existing.ai_confidence or 0.0), float(max_confidence or 0.0)
            )
            existing.severity = _max_severity(existing.severity, combined_severity)
            existing.image_path = original_rel_path
            existing.annotated_image_path = annotated_rel_path
            existing.bbox_json = json.dumps(pothole_boxes)
            existing.status_label = status_label
            linked_detection = existing
            deduplicated = True
        else:
            linked_detection = Detection(
                vehicle_id=vehicle_id,
                latitude=float(latitude),
                longitude=float(longitude),
                acceleration=float(acceleration),
                severity=combined_severity,
                ai_confidence=max_confidence,
                detected_at=datetime.utcnow(),
                detection_method="BOTH",
                image_path=original_rel_path,
                annotated_image_path=annotated_rel_path,
                bbox_json=json.dumps(pothole_boxes),
                status_label=status_label,
            )
            db.session.add(linked_detection)
            db.session.flush()
    else:
        status_label = "No Pothole Detected (Vibration Ignored)"

    analysis = ImageAnalysis(
        vehicle_id=vehicle_id,
        source_mode="vibration_camera",
        latitude=latitude,
        longitude=longitude,
        pothole_detected=pothole_detected,
        pothole_count=int(yolo_result["pothole_count"]),
        max_confidence=max_confidence,
        severity=linked_detection.severity if linked_detection else None,
        status_label=status_label,
        original_image_path=original_rel_path,
        annotated_image_path=annotated_rel_path,
        detections_json=json.dumps(
            {
                "potholes": yolo_result["potholes"],
                "other_road_damages": yolo_result["other_road_damages"],
            }
        ),
        linked_detection_id=linked_detection.id if linked_detection else None,
        created_at=datetime.utcnow(),
    )
    db.session.add(analysis)
    db.session.commit()

    crowd_info = {"cluster": None, "became_confirmed": False}
    if linked_detection is not None:
        cluster, became_confirmed = assign_detection_to_cluster(
            linked_detection, **(crowd_config or {})
        )
        crowd_info = {"cluster": cluster, "became_confirmed": became_confirmed}

    return analysis, linked_detection, deduplicated, proceed, crowd_info
