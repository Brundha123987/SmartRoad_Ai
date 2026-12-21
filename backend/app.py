"""Flask backend for SmartRoad-AI."""

from __future__ import annotations

import json
import logging
import math
import os
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from config import Config
from db_migrate import ensure_schema
from extensions import db
from models import (
    AmbulanceRouteLog,
    Detection,
    ImageAnalysis,
    PotholeCluster,
    RoadConditionEvent,
    SensorReading,
    SmsNotification,
    VehicleState,
)
from services.crowd_service import (
    get_crowd_summary,
    rebuild_all_clusters,
    serialize_cluster,
    sync_unassigned_detections,
)
from services.detection_service import (
    _find_recent_match,
    acceleration_to_severity,
    process_vibration_triggered_capture,
    record_vibration_detection,
    save_image_analysis_and_pothole,
)
from services.esp32_cam_service import (
    Esp32CamUnavailableError,
    capture_snapshot_from_esp32_cam,
)
from services.route_service import AmbulanceRouteOptimizer, DEMO_LOCATIONS
from services.sms_service import SmsAlertService
from services.vibration_analyzer import VibrationStateManager
from services.video_analyzer import (
    CONDITION_UNKNOWN,
    analyze_road_video,
    record_esp32_cam_clip,
)
from services.yolo_service import YoloPotholeDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("smartroad.app")

app = Flask(__name__)
app.config.from_object(Config)

if not app.config.get("SQLALCHEMY_DATABASE_URI"):
    raise RuntimeError(
        "SMARTROAD_DB_URI is not set. Create a .env file from .env.example or set SMARTROAD_DB_URI."
    )

db.init_app(app)

# Ensure media storage folders exist
Config.UPLOAD_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
Config.ANNOTATED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
Config.UPLOAD_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
Config.OUTPUT_VIDEO_PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)

yolo_detector = YoloPotholeDetector(
    model_path=Config.YOLO_MODEL_PATH,
    conf_threshold=Config.YOLO_CONF_THRESHOLD,
    imgsz=Config.YOLO_IMAGE_SIZE,
)

vibration_manager = VibrationStateManager(
    pothole_trigger_threshold=Config.VIBRATION_TRIGGER_THRESHOLD,
    continuous_threshold=Config.CONTINUOUS_VIB_THRESHOLD,
    window_seconds=Config.CONTINUOUS_VIB_WINDOW_SECONDS,
    min_samples=Config.CONTINUOUS_VIB_MIN_SAMPLES,
    recovery_threshold=Config.NORMAL_RECOVERY_THRESHOLD,
    recovery_seconds=Config.NORMAL_RECOVERY_SECONDS,
    cooldown_seconds=Config.ROUGH_ROAD_COOLDOWN_SECONDS,
)

sms_service = SmsAlertService(
    account_sid=Config.TWILIO_ACCOUNT_SID,
    auth_token=Config.TWILIO_AUTH_TOKEN,
    from_number=Config.TWILIO_FROM_NUMBER,
    admin_phone=Config.ADMIN_PHONE_NUMBER,
    demo_mode_flag=Config.SMS_DEMO_MODE,
    email_enabled=Config.EMAIL_ALERTS_ENABLED,
    smtp_host=Config.SMTP_HOST,
    smtp_port=Config.SMTP_PORT,
    smtp_user=Config.SMTP_USER,
    smtp_password=Config.SMTP_PASSWORD,
    alert_email_to=Config.ALERT_EMAIL_TO,
)

route_optimizer = AmbulanceRouteOptimizer(
    routing_provider=Config.ROUTING_PROVIDER,
    routing_api_key=Config.ROUTING_API_KEY,
    corridor_meters=Config.ROUTE_CORRIDOR_METERS,
    weights={
        "LOW": Config.ROUTE_WEIGHT_LOW,
        "MEDIUM": Config.ROUTE_WEIGHT_MEDIUM,
        "HIGH": Config.ROUTE_WEIGHT_HIGH,
        "CRITICAL": Config.ROUTE_WEIGHT_CRITICAL,
    },
    confirmed_multiplier=Config.ROUTE_CONFIRMED_MULTIPLIER,
)


def _maybe_send_crowd_sms(crowd_info: dict | None) -> dict | None:
    if not crowd_info:
        return None
    cluster = crowd_info.get("cluster")
    if not cluster:
        return None
    if crowd_info.get("became_confirmed") or (
        cluster.confirmation_status == "CROWD_CONFIRMED" and not cluster.sms_sent
    ):
        record, _sent_now = sms_service.send_crowd_confirmed_alert(cluster)
        return sms_service.serialize_notification(record) if record else None
    return None


def _check_uploaded_image_size(file_storage) -> bool:
    stream = file_storage.stream
    pos = stream.tell()
    stream.seek(0, os.SEEK_END)
    size = stream.tell()
    stream.seek(pos)
    return size <= Config.MAX_IMAGE_BYTES


def _media_url(rel_path: str | None) -> str | None:
    if not rel_path:
        return None
    normalized = rel_path.replace("\\", "/").lstrip("/")
    return f"/api/media/{normalized}"


def _parse_optional_float(value) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    return float(value)


def _crowd_config() -> dict:
    return {
        "radius_meters": Config.CROWD_GROUP_RADIUS_METERS,
        "partial_threshold": Config.CROWD_PARTIAL_THRESHOLD,
        "confirmed_threshold": Config.CROWD_CONFIRMED_THRESHOLD,
        "time_window_hours": Config.CROWD_TIME_WINDOW_HOURS,
    }


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_err):
    return (
        jsonify(
            {
                "status": "error",
                "message": f"Uploaded file exceeds maximum allowed size ({Config.MAX_UPLOAD_MB} MB).",
            }
        ),
        413,
    )


@app.route("/")
def home():
    return "SmartRoad AI Backend is Running!"


@app.route("/api/system-status", methods=["GET"])
def system_status():
    """Report current runtime capabilities and Simulation vs. Hardware mode status."""
    return jsonify(
        {
            "status": "ok",
            "mode": "HARDWARE" if Config.ESP32_CAM_CAPTURE_URL else "SIMULATION",
            "yolo_model_present": Config.YOLO_MODEL_PATH.exists(),
            "esp32_cam_configured": bool(Config.ESP32_CAM_CAPTURE_URL),
            "esp32_cam_capture_url": Config.ESP32_CAM_CAPTURE_URL,
            "sms_gateway": sms_service.get_gateway_status(),
            "routing_provider": Config.ROUTING_PROVIDER,
            "routing_api_key_configured": bool(Config.ROUTING_API_KEY),
            "crowd_thresholds": {
                "pending": Config.CROWD_PENDING_THRESHOLD,
                "partially_verified": Config.CROWD_PARTIAL_THRESHOLD,
                "crowd_confirmed": Config.CROWD_CONFIRMED_THRESHOLD,
                "radius_meters": Config.CROWD_GROUP_RADIUS_METERS,
            },
        }
    )


@app.route("/api/esp32-cam/config", methods=["GET", "POST"])
def esp32_cam_config():
    """Get or update the ESP32-CAM capture URL for Hardware Mode."""
    if request.method == "GET":
        return jsonify({
            "status": "ok",
            "mode": "HARDWARE" if Config.ESP32_CAM_CAPTURE_URL else "SIMULATION",
            "capture_url": Config.ESP32_CAM_CAPTURE_URL,
        })

    data = request.get_json(silent=True) or request.form or {}
    raw_url = str(data.get("capture_url", "")).strip()
    if raw_url:
        if not raw_url.startswith(("http://", "https://")):
            raw_url = f"http://{raw_url}"
        if raw_url.count("/") == 2:  # bare host like http://192.168.1.50
            raw_url = f"{raw_url}/capture"

    Config.ESP32_CAM_CAPTURE_URL = raw_url
    os.environ["ESP32_CAM_CAPTURE_URL"] = raw_url

    # Persist to .env so it survives restarts
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        lines = env_path.read_text(encoding="utf-8").splitlines()
        updated = False
        new_lines = []
        for line in lines:
            if line.strip().startswith("ESP32_CAM_CAPTURE_URL="):
                new_lines.append(f"ESP32_CAM_CAPTURE_URL={raw_url}")
                updated = True
            else:
                new_lines.append(line)
        if not updated:
            new_lines.append(f"ESP32_CAM_CAPTURE_URL={raw_url}")
        env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    return jsonify({
        "status": "ok",
        "mode": "HARDWARE" if Config.ESP32_CAM_CAPTURE_URL else "SIMULATION",
        "capture_url": Config.ESP32_CAM_CAPTURE_URL,
    })


@app.route("/api/detection", methods=["POST"])
def receive_detection():
    data = request.get_json(silent=True) or {}
    required = ("vehicle_id", "latitude", "longitude", "acceleration", "severity")
    missing = [field for field in required if field not in data or data[field] is None]
    if missing:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"Missing required field(s): {', '.join(missing)}",
                }
            ),
            400,
        )

    try:
        detection, deduplicated, crowd_info = record_vibration_detection(
            payload=data,
            dedup_window_seconds=Config.DEDUP_WINDOW_SECONDS,
            dedup_distance_meters=Config.DEDUP_DISTANCE_METERS,
            crowd_config=_crowd_config(),
        )
    except (TypeError, ValueError) as exc:
        return jsonify({"status": "error", "message": f"Invalid field value: {exc}"}), 400
    except Exception as exc:
        logger.exception("Failed to store detection")
        db.session.rollback()
        return jsonify({"status": "error", "message": f"Database error: {exc}"}), 500

    cluster = crowd_info.get("cluster")
    sms_alert = _maybe_send_crowd_sms(crowd_info)
    return jsonify(
        {
            "status": "success",
            "message": (
                "Detection merged with recent camera detection (no duplicate count)"
                if deduplicated
                else "Detection data stored successfully"
            ),
            "detection_id": detection.id,
            "detection_method": detection.detection_method,
            "deduplicated": deduplicated,
            "cluster_id": cluster.id if cluster else None,
            "confirmation_status": cluster.confirmation_status if cluster else None,
            "unique_vehicles": cluster.unique_vehicle_count if cluster else None,
            "sms_alert": sms_alert,
        }
    )


@app.route("/api/detect-image", methods=["POST"])
def detect_image():
    """Run YOLOv12 pothole detection on an uploaded image or live ESP32-CAM frame."""
    file = request.files.get("image")
    use_esp32_cam = (not file or not file.filename)

    if use_esp32_cam:
        if not Config.ESP32_CAM_CAPTURE_URL:
            return (
                jsonify({
                    "status": "error",
                    "message": "No image uploaded and ESP32_CAM_CAPTURE_URL is not configured.",
                }),
                400,
            )
        ext = ".jpg"
        safe_name = "esp32cam.jpg"
        source_mode = "camera"
    else:
        if not _check_uploaded_image_size(file):
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": f"Image exceeds maximum allowed size ({Config.MAX_UPLOAD_MB} MB).",
                    }
                ),
                413,
            )

        safe_name = secure_filename(file.filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in Config.ALLOWED_IMAGE_EXTENSIONS:
            allowed = ", ".join(sorted(Config.ALLOWED_IMAGE_EXTENSIONS))
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": f"Unsupported file type '{ext}'. Allowed types: {allowed}",
                    }
                ),
                400,
            )
        source_mode = (request.form.get("source_mode") or "upload").strip().lower()
        if source_mode not in {"upload", "camera"}:
            source_mode = "upload"

    try:
        latitude = _parse_optional_float(request.form.get("latitude"))
        longitude = _parse_optional_float(request.form.get("longitude"))
        acceleration = _parse_optional_float(request.form.get("acceleration")) or 0.0
        conf_override = _parse_optional_float(request.form.get("conf"))
    except ValueError as exc:
        return jsonify({"status": "error", "message": f"Invalid numeric parameter: {exc}"}), 400

    vehicle_id = (request.form.get("vehicle_id") or ("ESP32-01" if use_esp32_cam else "SIM_UPLOAD")).strip() or "ESP32-01"

    unique_stem = f"{uuid.uuid4().hex[:12]}_{Path(safe_name).stem or 'frame'}"
    original_filename = f"{unique_stem}{ext}"
    annotated_filename = f"{unique_stem}_annotated.jpg"

    original_abs = Config.UPLOAD_IMAGES_DIR / original_filename
    annotated_abs = Config.ANNOTATED_IMAGES_DIR / annotated_filename
    original_rel = f"uploads/images/{original_filename}"
    annotated_rel = f"outputs/images/{annotated_filename}"

    try:
        if use_esp32_cam:
            capture_snapshot_from_esp32_cam(
                capture_url=Config.ESP32_CAM_CAPTURE_URL,
                destination_path=original_abs,
                timeout_seconds=Config.ESP32_CAM_TIMEOUT_SECONDS,
            )
        else:
            file.save(str(original_abs))
        yolo_result = yolo_detector.detect_image(
            input_image_path=original_abs,
            annotated_output_path=annotated_abs,
            conf_threshold=conf_override,
        )
    except Esp32CamUnavailableError as exc:
        return (
            jsonify(
                {
                    "status": "camera_unavailable",
                    "pothole_detected": False,
                    "message": str(exc),
                }
            ),
            503,
        )
    except ValueError as exc:
        original_abs.unlink(missing_ok=True)
        return jsonify({"status": "error", "message": str(exc)}), 400
    except (FileNotFoundError, RuntimeError) as exc:
        logger.exception("YOLOv12 inference error")
        return jsonify({"status": "error", "message": str(exc)}), 503
    except Exception as exc:
        logger.exception("Unexpected error during image detection")
        return jsonify({"status": "error", "message": f"Image processing failed: {exc}"}), 500

    try:
        analysis, linked_detection, deduplicated, crowd_info = save_image_analysis_and_pothole(
            vehicle_id=vehicle_id,
            source_mode=source_mode,
            latitude=latitude,
            longitude=longitude,
            acceleration=acceleration,
            original_rel_path=original_rel,
            annotated_rel_path=annotated_rel,
            yolo_result=yolo_result,
            dedup_window_seconds=Config.DEDUP_WINDOW_SECONDS,
            dedup_distance_meters=Config.DEDUP_DISTANCE_METERS,
            crowd_config=_crowd_config(),
        )
    except Exception as exc:
        logger.exception("Failed to save image analysis to database")
        db.session.rollback()
        return jsonify({"status": "error", "message": f"Database error: {exc}"}), 500

    cluster = crowd_info.get("cluster")
    sms_alert = _maybe_send_crowd_sms(crowd_info)
    return jsonify(
        {
            "status": "success",
            "analysis_id": analysis.id,
            "detection_id": linked_detection.id if linked_detection else None,
            "detection_method": linked_detection.detection_method if linked_detection else None,
            "deduplicated": deduplicated,
            "cluster_id": cluster.id if cluster else None,
            "confirmation_status": cluster.confirmation_status if cluster else None,
            "unique_vehicles": cluster.unique_vehicle_count if cluster else None,
            "sms_alert": sms_alert,
            "vehicle_id": vehicle_id,
            "source_mode": source_mode,
            "latitude": latitude,
            "longitude": longitude,
            "pothole_detected": yolo_result["pothole_detected"],
            "status_label": yolo_result["status_label"],
            "pothole_count": yolo_result["pothole_count"],
            "max_confidence": yolo_result["max_confidence"],
            "severity": yolo_result["severity"],
            "potholes": yolo_result["potholes"],
            "other_road_damages": yolo_result["other_road_damages"],
            "original_image_path": original_rel,
            "annotated_image_path": annotated_rel,
            "original_image_url": _media_url(original_rel),
            "annotated_image_url": _media_url(annotated_rel),
            "created_at": analysis.created_at.isoformat() if analysis.created_at else None,
        }
    )


@app.route("/api/vibration-capture", methods=["POST"])
def vibration_triggered_capture():
    """Primary IoT flow: MPU6050 vibration -> ESP32-CAM capture -> YOLOv12 check -> proceed only if pothole."""
    json_body = request.get_json(silent=True) if request.is_json else None
    form_data = json_body if isinstance(json_body, dict) else request.form

    try:
        vehicle_id = (str(form_data.get("vehicle_id") or "ESP32-01")).strip() or "ESP32-01"
        latitude = float(form_data.get("latitude", 0.0))
        longitude = float(form_data.get("longitude", 0.0))
        acceleration = float(form_data.get("acceleration"))
        explicit_severity = form_data.get("severity")
        conf_override = _parse_optional_float(form_data.get("conf"))
        force_capture = str(form_data.get("force_capture", "false")).lower() == "true"
    except (TypeError, ValueError) as exc:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"Invalid or missing vibration telemetry fields (acceleration is required): {exc}",
                }
            ),
            400,
        )

    if not force_capture and acceleration < Config.VIBRATION_TRIGGER_THRESHOLD:
        return jsonify(
            {
                "status": "ignored",
                "proceed": False,
                "pothole_detected": False,
                "status_label": "Below Vibration Threshold",
                "message": (
                    f"Acceleration {acceleration:.2f}g is below trigger threshold "
                    f"({Config.VIBRATION_TRIGGER_THRESHOLD:.2f}g). Camera capture skipped."
                ),
                "vehicle_id": vehicle_id,
                "acceleration": acceleration,
            }
        )

    file = request.files.get("image")
    unique_stem = f"{uuid.uuid4().hex[:12]}_vib"

    if file and file.filename:
        if not _check_uploaded_image_size(file):
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": f"Image exceeds maximum allowed size ({Config.MAX_UPLOAD_MB} MB).",
                    }
                ),
                413,
            )
        safe_name = secure_filename(file.filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in Config.ALLOWED_IMAGE_EXTENSIONS:
            allowed = ", ".join(sorted(Config.ALLOWED_IMAGE_EXTENSIONS))
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": f"Unsupported file type '{ext}'. Allowed types: {allowed}",
                    }
                ),
                400,
            )
        original_filename = f"{unique_stem}_{Path(safe_name).stem or 'frame'}{ext}"
        original_abs = Config.UPLOAD_IMAGES_DIR / original_filename
        file.save(str(original_abs))
    else:
        original_filename = f"{unique_stem}_esp32cam.jpg"
        original_abs = Config.UPLOAD_IMAGES_DIR / original_filename
        try:
            capture_snapshot_from_esp32_cam(
                capture_url=Config.ESP32_CAM_CAPTURE_URL,
                destination_path=original_abs,
                timeout_seconds=Config.ESP32_CAM_TIMEOUT_SECONDS,
            )
        except Esp32CamUnavailableError as exc:
            return (
                jsonify(
                    {
                        "status": "camera_unavailable",
                        "proceed": False,
                        "message": str(exc),
                        "vehicle_id": vehicle_id,
                        "acceleration": acceleration,
                    }
                ),
                503,
            )

    annotated_filename = f"{Path(original_filename).stem}_annotated.jpg"
    annotated_abs = Config.ANNOTATED_IMAGES_DIR / annotated_filename
    original_rel = f"uploads/images/{original_filename}"
    annotated_rel = f"outputs/images/{annotated_filename}"

    try:
        yolo_result = yolo_detector.detect_image(
            input_image_path=original_abs,
            annotated_output_path=annotated_abs,
            conf_threshold=conf_override,
        )
    except ValueError as exc:
        original_abs.unlink(missing_ok=True)
        return jsonify({"status": "error", "message": str(exc)}), 400
    except (FileNotFoundError, RuntimeError) as exc:
        logger.exception("YOLOv12 inference error during vibration capture")
        return jsonify({"status": "error", "message": str(exc)}), 503
    except Exception as exc:
        logger.exception("Unexpected error during vibration-triggered detection")
        return jsonify({"status": "error", "message": f"Image processing failed: {exc}"}), 500

    try:
        analysis, linked_detection, deduplicated, proceed, crowd_info = (
            process_vibration_triggered_capture(
                vehicle_id=vehicle_id,
                latitude=latitude,
                longitude=longitude,
                acceleration=acceleration,
                explicit_severity=str(explicit_severity) if explicit_severity else None,
                original_rel_path=original_rel,
                annotated_rel_path=annotated_rel,
                yolo_result=yolo_result,
                dedup_window_seconds=Config.DEDUP_WINDOW_SECONDS,
                dedup_distance_meters=Config.DEDUP_DISTANCE_METERS,
                crowd_config=_crowd_config(),
            )
        )
    except Exception as exc:
        logger.exception("Database error saving vibration-triggered capture")
        db.session.rollback()
        return jsonify({"status": "error", "message": f"Database error: {exc}"}), 500

    cluster = crowd_info.get("cluster")
    sms_alert = _maybe_send_crowd_sms(crowd_info)
    return jsonify(
        {
            "status": "success",
            "proceed": proceed,
            "message": (
                "Vibration confirmed as pothole by YOLOv12. Proceeding with detection storage."
                if proceed
                else "Vibration triggered camera check, but no pothole detected. Not recorded as pothole."
            ),
            "analysis_id": analysis.id,
            "detection_id": linked_detection.id if linked_detection else None,
            "detection_method": linked_detection.detection_method if linked_detection else None,
            "deduplicated": deduplicated,
            "cluster_id": cluster.id if cluster else None,
            "confirmation_status": cluster.confirmation_status if cluster else None,
            "unique_vehicles": cluster.unique_vehicle_count if cluster else None,
            "sms_alert": sms_alert,
            "vehicle_id": vehicle_id,
            "latitude": latitude,
            "longitude": longitude,
            "acceleration": acceleration,
            "pothole_detected": yolo_result["pothole_detected"],
            "status_label": analysis.status_label,
            "pothole_count": yolo_result["pothole_count"],
            "max_confidence": yolo_result["max_confidence"],
            "severity": linked_detection.severity if linked_detection else None,
            "potholes": yolo_result["potholes"],
            "original_image_url": _media_url(original_rel),
            "annotated_image_url": _media_url(annotated_rel),
            "created_at": analysis.created_at.isoformat() if analysis.created_at else None,
        }
    )


@app.route("/api/image-analyses", methods=["GET"])
def get_image_analyses():
    """Return recent YOLOv12 image analysis records."""
    limit = min(max(request.args.get("limit", default=20, type=int), 1), 100)
    rows = (
        ImageAnalysis.query.order_by(ImageAnalysis.created_at.desc(), ImageAnalysis.id.desc())
        .limit(limit)
        .all()
    )
    return jsonify(
        [
            {
                "id": row.id,
                "vehicle_id": row.vehicle_id,
                "source_mode": row.source_mode,
                "latitude": row.latitude,
                "longitude": row.longitude,
                "pothole_detected": row.pothole_detected,
                "pothole_count": row.pothole_count,
                "max_confidence": row.max_confidence,
                "severity": row.severity,
                "status_label": row.status_label,
                "linked_detection_id": row.linked_detection_id,
                "original_image_url": _media_url(row.original_image_path),
                "annotated_image_url": _media_url(row.annotated_image_path),
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in rows
        ]
    )


@app.route("/api/media/<path:rel_path>")
def serve_media(rel_path: str):
    """Serve uploaded or annotated images/videos safely from backend/media."""
    return send_from_directory(str(Config.MEDIA_ROOT), rel_path)


# ---------------- PHASE 3: CONTINUOUS VIBRATION & ROUGH-ROAD ANALYSIS ----------------


def _serialize_road_event(event: RoadConditionEvent) -> dict:
    summary = {}
    if event.analysis_summary_json:
        try:
            summary = json.loads(event.analysis_summary_json)
        except Exception:
            summary = {}
    return {
        "id": event.id,
        "vehicle_id": event.vehicle_id,
        "state": event.state,
        "road_condition": event.road_condition,
        "alert_message": event.alert_message,
        "latitude": event.latitude,
        "longitude": event.longitude,
        "avg_acceleration": event.avg_acceleration,
        "max_acceleration": event.max_acceleration,
        "vibration_duration_sec": event.vibration_duration_sec,
        "video_url": _media_url(event.video_path),
        "preview_image_url": _media_url(event.preview_image_path),
        "video_duration_sec": event.video_duration_sec,
        "frames_analyzed": event.frames_analyzed,
        "potholes_in_video": event.potholes_in_video,
        "cracks_in_video": event.cracks_in_video,
        "camera_available": event.camera_available,
        "metrics": summary.get("metrics", {}),
        "created_at": event.created_at.isoformat() if event.created_at else None,
    }


@app.route("/api/telemetry/vibration", methods=["POST"])
def ingest_vibration_telemetry():
    """Analyze single or batched MPU6050 readings for isolated vs. continuous vibration."""
    data = request.get_json(silent=True) or {}
    vehicle_id = str(data.get("vehicle_id") or "ESP32-01").strip() or "ESP32-01"

    if isinstance(data.get("samples"), list) and data["samples"]:
        samples = data["samples"]
    elif "acceleration" in data:
        samples = [
            {
                "acceleration": data["acceleration"],
                "latitude": data.get("latitude"),
                "longitude": data.get("longitude"),
                "timestamp_offset_sec": data.get("timestamp_offset_sec"),
                "timestamp": data.get("timestamp"),
            }
        ]
    else:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Provide 'acceleration' or a non-empty 'samples' array.",
                }
            ),
            400,
        )

    try:
        state_result = vibration_manager.process_samples(vehicle_id=vehicle_id, samples=samples)
    except (TypeError, ValueError) as exc:
        return jsonify({"status": "error", "message": f"Invalid vibration telemetry: {exc}"}), 400
    except Exception as exc:
        logger.exception("Telemetry state processing error")
        db.session.rollback()
        return jsonify({"status": "error", "message": f"Database error: {exc}"}), 500

    recorded_event = None
    if state_result["should_record_video"]:
        # Hardware Mode: try capturing ~5s clip from ESP32-CAM if configured; handle offline gracefully.
        if Config.ESP32_CAM_CAPTURE_URL:
            unique_stem = f"{uuid.uuid4().hex[:12]}_rough"
            video_filename = f"{unique_stem}.mp4"
            preview_filename = f"{unique_stem}_preview.jpg"
            video_abs = Config.UPLOAD_VIDEOS_DIR / video_filename
            preview_abs = Config.OUTPUT_VIDEO_PREVIEWS_DIR / preview_filename
            video_rel = f"uploads/videos/{video_filename}"
            preview_rel = f"outputs/video_previews/{preview_filename}"

            try:
                record_esp32_cam_clip(
                    capture_url=Config.ESP32_CAM_CAPTURE_URL,
                    output_video_path=video_abs,
                    duration_seconds=Config.VIDEO_RECORD_SECONDS,
                    timeout_seconds=Config.ESP32_CAM_TIMEOUT_SECONDS,
                )
                analysis = analyze_road_video(
                    video_path=video_abs,
                    yolo_detector=yolo_detector,
                    preview_output_path=preview_abs,
                    avg_acceleration=state_result["window_avg_acceleration"],
                    max_acceleration=state_result["window_max_acceleration"],
                    sample_fps=Config.VIDEO_SAMPLE_FPS,
                )
                event = RoadConditionEvent(
                    vehicle_id=vehicle_id,
                    state=state_result["current_state"],
                    road_condition=analysis["road_condition"],
                    alert_message=analysis["alert_message"],
                    latitude=state_result["latitude"],
                    longitude=state_result["longitude"],
                    avg_acceleration=state_result["window_avg_acceleration"],
                    max_acceleration=state_result["window_max_acceleration"],
                    vibration_duration_sec=state_result["window_duration_sec"],
                    video_path=video_rel,
                    preview_image_path=preview_rel if preview_abs.exists() else None,
                    video_duration_sec=analysis["video_duration_sec"],
                    frames_analyzed=analysis["frames_analyzed"],
                    potholes_in_video=analysis["potholes_in_video"],
                    cracks_in_video=analysis["cracks_in_video"],
                    camera_available=analysis["camera_available"],
                    analysis_summary_json=json.dumps(analysis),
                    created_at=datetime.utcnow(),
                )
            except Esp32CamUnavailableError as exc:
                event = RoadConditionEvent(
                    vehicle_id=vehicle_id,
                    state=state_result["current_state"],
                    road_condition=CONDITION_UNKNOWN,
                    alert_message=f"Continuous vibration observed, but camera unavailable: {exc}",
                    latitude=state_result["latitude"],
                    longitude=state_result["longitude"],
                    avg_acceleration=state_result["window_avg_acceleration"],
                    max_acceleration=state_result["window_max_acceleration"],
                    vibration_duration_sec=state_result["window_duration_sec"],
                    camera_available=False,
                    created_at=datetime.utcnow(),
                )
            db.session.add(event)
            v_row = db.session.get(VehicleState, vehicle_id)
            if v_row:
                v_row.last_condition = event.road_condition
            db.session.commit()
            recorded_event = _serialize_road_event(event)
        else:
            # Simulation Mode or camera-pending: return flag instructing client/simulator to upload a 5s video.
            state_result["video_upload_expected"] = True
            state_result["recommended_video_duration_sec"] = Config.VIDEO_RECORD_SECONDS
    else:
        state_result["video_upload_expected"] = False

    return jsonify(
        {
            "status": "success",
            "telemetry": state_result,
            "road_condition_event": recorded_event,
        }
    )


@app.route("/api/road-condition/analyze-video", methods=["POST"])
def analyze_road_condition_video():
    """Analyze a ~5-second uploaded road video + vibration context to classify road condition."""
    vehicle_id = (request.form.get("vehicle_id") or "SIM_VIDEO_01").strip() or "SIM_VIDEO_01"
    try:
        latitude = _parse_optional_float(request.form.get("latitude"))
        longitude = _parse_optional_float(request.form.get("longitude"))
        avg_acceleration = _parse_optional_float(request.form.get("avg_acceleration")) or 0.0
        max_acceleration = _parse_optional_float(request.form.get("max_acceleration")) or avg_acceleration
        vib_duration = _parse_optional_float(request.form.get("vibration_duration_sec")) or float(
            Config.VIDEO_RECORD_SECONDS
        )
    except ValueError as exc:
        return jsonify({"status": "error", "message": f"Invalid numeric parameter: {exc}"}), 400

    file = request.files.get("video")
    if not file or not file.filename:
        # Handle missing video gracefully without assuming off-road from vibration alone
        event = RoadConditionEvent(
            vehicle_id=vehicle_id,
            state="ROUGH_ROAD_ANALYSIS",
            road_condition=CONDITION_UNKNOWN,
            alert_message="No video provided; cannot classify road surface from vibration alone.",
            latitude=latitude,
            longitude=longitude,
            avg_acceleration=avg_acceleration,
            max_acceleration=max_acceleration,
            vibration_duration_sec=vib_duration,
            camera_available=False,
            created_at=datetime.utcnow(),
        )
        db.session.add(event)
        db.session.commit()
        return jsonify({"status": "success", "event": _serialize_road_event(event)})

    safe_name = secure_filename(file.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in Config.ALLOWED_VIDEO_EXTENSIONS:
        allowed = ", ".join(sorted(Config.ALLOWED_VIDEO_EXTENSIONS))
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"Unsupported video type '{ext}'. Allowed types: {allowed}",
                }
            ),
            400,
        )

    unique_stem = f"{uuid.uuid4().hex[:12]}_{Path(safe_name).stem or 'road_clip'}"
    video_filename = f"{unique_stem}{ext}"
    preview_filename = f"{unique_stem}_preview.jpg"
    video_abs = Config.UPLOAD_VIDEOS_DIR / video_filename
    preview_abs = Config.OUTPUT_VIDEO_PREVIEWS_DIR / preview_filename
    video_rel = f"uploads/videos/{video_filename}"
    preview_rel = f"outputs/video_previews/{preview_filename}"

    try:
        file.save(str(video_abs))
        analysis = analyze_road_video(
            video_path=video_abs,
            yolo_detector=yolo_detector,
            preview_output_path=preview_abs,
            avg_acceleration=avg_acceleration,
            max_acceleration=max_acceleration,
            sample_fps=Config.VIDEO_SAMPLE_FPS,
        )
    except Exception as exc:
        logger.exception("Road video analysis failed")
        return jsonify({"status": "error", "message": f"Video analysis failed: {exc}"}), 500

    v_state = db.session.get(VehicleState, vehicle_id)
    current_state = v_state.current_state if v_state else "ROUGH_ROAD_ANALYSIS"

    event = RoadConditionEvent(
        vehicle_id=vehicle_id,
        state=current_state,
        road_condition=analysis["road_condition"],
        alert_message=analysis["alert_message"],
        latitude=latitude,
        longitude=longitude,
        avg_acceleration=avg_acceleration,
        max_acceleration=max_acceleration,
        vibration_duration_sec=vib_duration,
        video_path=video_rel,
        preview_image_path=preview_rel if preview_abs.exists() else None,
        video_duration_sec=analysis["video_duration_sec"],
        frames_analyzed=analysis["frames_analyzed"],
        potholes_in_video=analysis["potholes_in_video"],
        cracks_in_video=analysis["cracks_in_video"],
        camera_available=analysis["camera_available"],
        analysis_summary_json=json.dumps(analysis),
        created_at=datetime.utcnow(),
    )
    db.session.add(event)
    if v_state:
        v_state.last_condition = analysis["road_condition"]
        v_state.updated_at = datetime.utcnow()
    db.session.commit()

    return jsonify({"status": "success", "event": _serialize_road_event(event)})


@app.route("/api/road-condition/events", methods=["GET"])
def get_road_condition_events():
    """Return recent road-condition video analysis events."""
    limit = min(max(request.args.get("limit", default=20, type=int), 1), 100)
    rows = (
        RoadConditionEvent.query.order_by(
            RoadConditionEvent.created_at.desc(), RoadConditionEvent.id.desc()
        )
        .limit(limit)
        .all()
    )
    return jsonify([_serialize_road_event(row) for row in rows])


@app.route("/api/road-condition/state", methods=["GET"])
def get_road_condition_state():
    """Return current vibration state machine status per vehicle."""
    vehicle_id = request.args.get("vehicle_id")
    if vehicle_id:
        row = db.session.get(VehicleState, vehicle_id.strip())
        if not row:
            return jsonify(
                {
                    "vehicle_id": vehicle_id.strip(),
                    "current_state": "NORMAL",
                    "last_condition": "Normal road",
                    "last_acceleration": 0.0,
                }
            )
        return jsonify(vibration_manager.serialize_state(row))

    rows = VehicleState.query.order_by(VehicleState.updated_at.desc()).all()
    return jsonify([vibration_manager.serialize_state(r) for r in rows])


@app.route("/api/road-condition/reset", methods=["POST"])
def reset_road_condition_state():
    """Reset a vehicle's state machine back to NORMAL (useful for Simulation Mode testing)."""
    data = request.get_json(silent=True) or {}
    vehicle_id = str(data.get("vehicle_id") or "SIM_VEH_01").strip() or "SIM_VEH_01"
    state = vibration_manager.reset_vehicle(vehicle_id)
    return jsonify({"status": "success", "state": state})


# ---------------- RAW ESP32 SENSOR TELEMETRY (MPU6050 + GPS) ----------------


def _serialize_sensor_reading(row: SensorReading) -> dict:
    return {
        "id": row.id,
        "vehicle_id": row.vehicle_id,
        "mpu_connected": bool(row.mpu_connected),
        "accel_x": row.accel_x,
        "accel_y": row.accel_y,
        "accel_z": row.accel_z,
        "total_accel": row.total_accel,
        "gyro_x": row.gyro_x,
        "gyro_y": row.gyro_y,
        "gyro_z": row.gyro_z,
        "temperature": row.temperature,
        "gps_valid": bool(row.gps_valid),
        "latitude": row.latitude,
        "longitude": row.longitude,
        "satellites": row.satellites,
        "speed_kmph": row.speed_kmph,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


@app.route("/api/sensor-readings", methods=["POST"])
def ingest_sensor_reading():
    """Store raw MPU6050 + GPS readings from the ESP32 car and update road/pothole state."""
    data = request.get_json(silent=True) or {}
    vehicle_id = str(data.get("vehicle_id") or "ESP32-01").strip() or "ESP32-01"

    try:
        mpu_connected = bool(data.get("mpu_connected", True))
        accel_x = float(data.get("accel_x", 0.0))
        accel_y = float(data.get("accel_y", 0.0))
        accel_z = float(data.get("accel_z", 0.0))
        raw_total = data.get("total_accel")
        total_accel = (
            float(raw_total)
            if raw_total is not None
            else round(math.sqrt(accel_x * accel_x + accel_y * accel_y + accel_z * accel_z), 4)
        )
        gyro_x = float(data.get("gyro_x", 0.0))
        gyro_y = float(data.get("gyro_y", 0.0))
        gyro_z = float(data.get("gyro_z", 0.0))
        temperature = _parse_optional_float(data.get("temperature"))
        gps_valid = bool(data.get("gps_valid", False))
        latitude = _parse_optional_float(data.get("latitude"))
        longitude = _parse_optional_float(data.get("longitude"))
        raw_sats = data.get("satellites")
        satellites = int(raw_sats) if raw_sats is not None and str(raw_sats).strip() != "" else None
        speed_kmph = _parse_optional_float(data.get("speed_kmph"))
    except (TypeError, ValueError) as exc:
        return jsonify({"status": "error", "message": f"Invalid sensor payload: {exc}"}), 400

    try:
        reading = SensorReading(
            vehicle_id=vehicle_id,
            mpu_connected=mpu_connected,
            accel_x=accel_x,
            accel_y=accel_y,
            accel_z=accel_z,
            total_accel=total_accel,
            gyro_x=gyro_x,
            gyro_y=gyro_y,
            gyro_z=gyro_z,
            temperature=temperature,
            gps_valid=gps_valid,
            latitude=latitude,
            longitude=longitude,
            satellites=satellites,
            speed_kmph=speed_kmph,
            created_at=datetime.utcnow(),
        )
        db.session.add(reading)
        db.session.commit()

        telemetry_state = None
        if mpu_connected:
            telemetry_state = vibration_manager.process_samples(
                vehicle_id=vehicle_id,
                samples=[
                    {
                        "acceleration": total_accel,
                        "latitude": latitude,
                        "longitude": longitude,
                    }
                ],
            )

        detection_id = None
        sms_alert = None
        has_coords = (
            latitude is not None
            and longitude is not None
            and not (latitude == 0.0 and longitude == 0.0)
        )
        if mpu_connected and has_coords and total_accel >= Config.VIBRATION_TRIGGER_THRESHOLD:
            recent_vib = _find_recent_match(
                vehicle_id=vehicle_id,
                latitude=latitude,
                longitude=longitude,
                methods=("VIBRATION", "BOTH"),
                window_seconds=Config.DEDUP_WINDOW_SECONDS,
                distance_meters=Config.DEDUP_DISTANCE_METERS,
            )
            if recent_vib is None:
                detection, _dedup, crowd_info = record_vibration_detection(
                    payload={
                        "vehicle_id": vehicle_id,
                        "latitude": latitude,
                        "longitude": longitude,
                        "acceleration": total_accel,
                        "severity": acceleration_to_severity(total_accel),
                    },
                    dedup_window_seconds=Config.DEDUP_WINDOW_SECONDS,
                    dedup_distance_meters=Config.DEDUP_DISTANCE_METERS,
                    crowd_config=_crowd_config(),
                )
                detection_id = detection.id
                sms_alert = _maybe_send_crowd_sms(crowd_info)
    except Exception as exc:
        logger.exception("Failed to store ESP32 sensor reading")
        db.session.rollback()
        return jsonify({"status": "error", "message": f"Database error: {exc}"}), 500

    return jsonify(
        {
            "status": "success",
            "reading_id": reading.id,
            "detection_id": detection_id,
            "sms_alert": sms_alert,
            "telemetry": telemetry_state,
            "reading": _serialize_sensor_reading(reading),
        }
    )


@app.route("/api/sensor-readings", methods=["GET"])
def get_sensor_readings():
    """Return recent raw MPU6050 + GPS readings stored from ESP32 nodes."""
    limit = min(max(request.args.get("limit", default=50, type=int), 1), 200)
    vehicle_id = request.args.get("vehicle_id")
    query = SensorReading.query
    if vehicle_id:
        query = query.filter(SensorReading.vehicle_id == vehicle_id.strip())
    rows = query.order_by(SensorReading.id.desc()).limit(limit).all()
    return jsonify([_serialize_sensor_reading(r) for r in rows])


# ---------------- CROWD CONFIRMATION ----------------


@app.route("/api/crowd-confirmation", methods=["GET"])
def crowd_confirmation():
    """Return GPS-grouped pothole clusters with distinct vehicle counts and status."""
    sync_unassigned_detections(**_crowd_config())
    status_filter = request.args.get("status")

    query = PotholeCluster.query
    if status_filter:
        query = query.filter(
            PotholeCluster.confirmation_status == status_filter.strip().upper()
        )

    clusters = query.order_by(
        PotholeCluster.unique_vehicle_count.desc(),
        PotholeCluster.last_detected_at.desc(),
    ).all()
    return jsonify([serialize_cluster(c) for c in clusters])


@app.route("/api/crowd-confirmation/summary", methods=["GET"])
def crowd_confirmation_summary():
    """Return summary counts of Pending, Partially Verified, and Crowd Confirmed potholes."""
    sync_unassigned_detections(**_crowd_config())
    summary = get_crowd_summary()
    summary["thresholds"] = {
        "pending": Config.CROWD_PENDING_THRESHOLD,
        "partially_verified": Config.CROWD_PARTIAL_THRESHOLD,
        "crowd_confirmed": Config.CROWD_CONFIRMED_THRESHOLD,
        "group_radius_meters": Config.CROWD_GROUP_RADIUS_METERS,
    }
    return jsonify(summary)


@app.route("/api/crowd-confirmation/rebuild", methods=["POST"])
def crowd_confirmation_rebuild():
    """Rebuild all pothole clusters from existing detection records."""
    grouped = rebuild_all_clusters(**_crowd_config())
    return jsonify(
        {
            "status": "success",
            "grouped_detections": grouped,
            "summary": get_crowd_summary(),
        }
    )


# ---------------- PHASE 5: SMS ALERTS ----------------


@app.route("/api/sms-alerts", methods=["GET"])
def get_sms_alerts():
    """Return SMS notification history and current gateway/demo status."""
    limit = min(max(request.args.get("limit", default=30, type=int), 1), 100)
    rows = (
        SmsNotification.query.order_by(
            SmsNotification.created_at.desc(), SmsNotification.id.desc()
        )
        .limit(limit)
        .all()
    )
    return jsonify(
        {
            "gateway": sms_service.get_gateway_status(),
            "notifications": [sms_service.serialize_notification(r) for r in rows],
        }
    )


@app.route("/api/sms-alerts/test", methods=["POST"])
def send_test_sms_alert():
    """Trigger a safe administrator test SMS (live Twilio or Demo Mode log)."""
    data = request.get_json(silent=True) or {}
    try:
        latitude = float(data.get("latitude", 12.9716))
        longitude = float(data.get("longitude", 77.5946))
        confirmations = int(data.get("confirmations", 3))
    except (TypeError, ValueError) as exc:
        return jsonify({"status": "error", "message": f"Invalid test parameters: {exc}"}), 400

    severity = str(data.get("severity") or "HIGH").upper()
    record = sms_service.send_test_alert(
        severity=severity,
        latitude=latitude,
        longitude=longitude,
        confirmations=confirmations,
    )
    return jsonify(
        {
            "status": "success",
            "gateway": sms_service.get_gateway_status(),
            "notification": sms_service.serialize_notification(record),
        }
    )


# ---------------- PHASE 6: AMBULANCE ROUTE OPTIMIZATION ----------------


@app.route("/api/ambulance-routes/presets", methods=["GET"])
def get_ambulance_route_presets():
    """Return built-in Demo Mode locations and active routing configuration."""
    seen = {}
    for lat, lng, label in DEMO_LOCATIONS.values():
        seen[label] = {"label": label, "latitude": lat, "longitude": lng}
    return jsonify(
        {
            "routing_provider": Config.ROUTING_PROVIDER,
            "api_key_configured": bool(Config.ROUTING_API_KEY),
            "corridor_meters": Config.ROUTE_CORRIDOR_METERS,
            "weights": route_optimizer.weights,
            "presets": list(seen.values()),
        }
    )


@app.route("/api/ambulance-routes/optimize", methods=["POST"])
def optimize_ambulance_route():
    """Compare alternative ambulance routes by travel time and stored MySQL pothole risk."""
    data = request.get_json(silent=True) or {}
    origin = str(data.get("origin") or "").strip()
    destination = str(data.get("destination") or "").strip()
    force_demo = bool(data.get("force_demo", False))
    save_log = bool(data.get("save_log", True))

    if not origin or not destination:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Both 'origin' and 'destination' are required.",
                }
            ),
            400,
        )

    sync_unassigned_detections(**_crowd_config())

    try:
        result = route_optimizer.optimize_route(
            origin_query=origin,
            destination_query=destination,
            force_demo=force_demo,
            save_log=save_log,
        )
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    except Exception as exc:
        logger.exception("Ambulance route optimization failed")
        db.session.rollback()
        return jsonify({"status": "error", "message": f"Route optimization failed: {exc}"}), 500

    return jsonify(result)


@app.route("/api/ambulance-routes/history", methods=["GET"])
def get_ambulance_route_history():
    """Return recent ambulance route optimization queries."""
    limit = min(max(request.args.get("limit", default=15, type=int), 1), 100)
    rows = (
        AmbulanceRouteLog.query.order_by(
            AmbulanceRouteLog.created_at.desc(), AmbulanceRouteLog.id.desc()
        )
        .limit(limit)
        .all()
    )
    return jsonify(
        [
            {
                "id": r.id,
                "origin_label": r.origin_label,
                "destination_label": r.destination_label,
                "routing_mode": r.routing_mode,
                "recommended_route_name": r.recommended_route_name,
                "recommended_travel_min": r.recommended_travel_min,
                "recommended_risk_penalty": r.recommended_risk_penalty,
                "recommended_cost": r.recommended_cost,
                "explanation": r.explanation,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    )


# ---------------- ROAD HEALTH SCORE ----------------


@app.route("/api/road-health", methods=["GET"])
def road_health():
    detections = Detection.query.all()

    if not detections:
        return jsonify(
            {
                "status": "success",
                "health_score": 100,
                "category": "GOOD",
                "total_detections": 0,
                "unique_vehicles": 0,
            }
        )

    detection_count = len(detections)
    detection_damage = min(detection_count * 5, 40)

    severity_damage = 0
    for detection in detections:
        if detection.severity == "LOW":
            severity_damage += 2
        elif detection.severity == "MEDIUM":
            severity_damage += 4
        elif detection.severity in ("HIGH", "CRITICAL"):
            severity_damage += 5

    severity_damage = min(severity_damage, 40)

    unique_vehicles = {detection.vehicle_id for detection in detections}
    vehicle_count = len(unique_vehicles)
    crowd_damage = 20 if vehicle_count >= 2 else 5

    damage_score = min(detection_damage + severity_damage + crowd_damage, 100)
    health_score = 100 - damage_score

    if health_score >= 80:
        category = "GOOD"
    elif health_score >= 60:
        category = "MODERATE"
    elif health_score >= 30:
        category = "POOR"
    else:
        category = "CRITICAL"

    return jsonify(
        {
            "status": "success",
            "health_score": health_score,
            "category": category,
            "total_detections": detection_count,
            "unique_vehicles": vehicle_count,
        }
    )


@app.route("/api/final-assessment", methods=["GET"])
def final_assessment():
    detections = Detection.query.all()

    if not detections:
        return jsonify(
            {
                "status": "success",
                "assessment": "GOOD",
                "score": 0,
                "message": "No road problems detected",
            }
        )

    total_score = 0

    for detection in detections:
        if detection.severity == "LOW":
            total_score += 1
        elif detection.severity == "MEDIUM":
            total_score += 2
        elif detection.severity in ("HIGH", "CRITICAL"):
            total_score += 3

    for detection in detections:
        if detection.ai_confidence is not None:
            if detection.ai_confidence >= 0.75:
                total_score += 3
            elif detection.ai_confidence >= 0.50:
                total_score += 2
            else:
                total_score += 1

    unique_vehicles = {detection.vehicle_id for detection in detections}
    vehicle_count = len(unique_vehicles)
    if vehicle_count >= 2:
        total_score += 2

    if total_score <= 2:
        assessment = "GOOD"
    elif total_score <= 4:
        assessment = "MODERATE"
    elif total_score <= 6:
        assessment = "POOR"
    else:
        assessment = "CRITICAL"

    return jsonify(
        {
            "status": "success",
            "score": total_score,
            "assessment": assessment,
            "unique_vehicles": vehicle_count,
            "total_detections": len(detections),
        }
    )


@app.route("/api/detections", methods=["GET"])
def get_detections():
    detections = Detection.query.order_by(Detection.id.asc()).all()
    result = []

    for detection in detections:
        result.append(
            {
                "id": detection.id,
                "vehicle_id": detection.vehicle_id,
                "latitude": detection.latitude,
                "longitude": detection.longitude,
                "acceleration": detection.acceleration,
                "severity": detection.severity,
                "ai_confidence": detection.ai_confidence,
                "detection_method": detection.detection_method or "VIBRATION",
                "status_label": detection.status_label,
                "cluster_id": detection.cluster_id,
                "image_url": _media_url(detection.image_path),
                "annotated_image_url": _media_url(detection.annotated_image_path),
                "detected_at": detection.detected_at.isoformat()
                if detection.detected_at
                else None,
            }
        )

    return jsonify(result)


@app.route("/dashboard")
def dashboard():
    dashboard_folder = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "dashboard")
    )
    return send_from_directory(dashboard_folder, "index.html")


@app.route("/test-image")
def test_image_page():
    """Lightweight Phase 2 test UI for uploading road images without ESP32 hardware."""
    return send_from_directory(os.path.dirname(__file__), "test_image_upload.html")


@app.route("/test-road-condition")
def test_road_condition_page():
    """Lightweight Phase 3 test UI for continuous vibration & 5-second video analysis."""
    return send_from_directory(os.path.dirname(__file__), "test_vibration_road.html")


if __name__ == "__main__":
    with app.app_context():
        ensure_schema()
        sync_unassigned_detections(**_crowd_config())

    port = int(os.environ.get("PORT", "5000"))
    debug_mode = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
