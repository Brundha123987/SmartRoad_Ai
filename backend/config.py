"""Centralized configuration for the SmartRoad-AI Flask backend."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent


def load_env_file(env_path: Path) -> None:
    """Load key=value pairs from a local .env file without overriding existing env vars."""
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_env_file(PROJECT_ROOT / ".env")


def _resolve_project_path(raw_path: str) -> Path:
    candidate = Path(raw_path)
    return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)


class Config:
    """Application settings loaded from environment variables."""

    SECRET_KEY = os.environ.get("SMARTROAD_SECRET_KEY", "smartroad-dev-only")
    SQLALCHEMY_DATABASE_URI = os.environ.get("SMARTROAD_DB_URI", "")
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "10"))
    MAX_IMAGE_BYTES = MAX_UPLOAD_MB * 1024 * 1024
    MAX_VIDEO_UPLOAD_MB = int(os.environ.get("MAX_VIDEO_UPLOAD_MB", "50"))
    MAX_CONTENT_LENGTH = max(MAX_UPLOAD_MB, MAX_VIDEO_UPLOAD_MB) * 1024 * 1024
    ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

    YOLO_MODEL_PATH = _resolve_project_path(
        os.environ.get("YOLO_MODEL_PATH", "ai/yolo12s_RDD2022_best.pt")
    )
    YOLO_CONF_THRESHOLD = float(os.environ.get("YOLO_CONF_THRESHOLD", "0.25"))
    YOLO_IMAGE_SIZE = int(os.environ.get("YOLO_IMAGE_SIZE", "640"))

    MEDIA_ROOT = BACKEND_DIR / "media"
    UPLOAD_IMAGES_DIR = MEDIA_ROOT / "uploads" / "images"
    ANNOTATED_IMAGES_DIR = MEDIA_ROOT / "outputs" / "images"
    UPLOAD_VIDEOS_DIR = MEDIA_ROOT / "uploads" / "videos"
    OUTPUT_VIDEO_PREVIEWS_DIR = MEDIA_ROOT / "outputs" / "video_previews"

    DEDUP_WINDOW_SECONDS = int(os.environ.get("DEDUP_WINDOW_SECONDS", "12"))
    DEDUP_DISTANCE_METERS = float(os.environ.get("DEDUP_DISTANCE_METERS", "15.0"))

    # Hardware / Vibration-Triggered ESP32-CAM settings
    VIBRATION_TRIGGER_THRESHOLD = float(
        os.environ.get("VIBRATION_TRIGGER_THRESHOLD", "1.5")
    )
    ESP32_CAM_CAPTURE_URL = os.environ.get("ESP32_CAM_CAPTURE_URL", "").strip()
    ESP32_CAM_TIMEOUT_SECONDS = int(os.environ.get("ESP32_CAM_TIMEOUT_SECONDS", "5"))

    # Phase 3 Continuous Vibration & Rough-Road Video Analysis
    CONTINUOUS_VIB_THRESHOLD = float(
        os.environ.get("CONTINUOUS_VIB_THRESHOLD", "1.6")
    )
    CONTINUOUS_VIB_WINDOW_SECONDS = float(
        os.environ.get("CONTINUOUS_VIB_WINDOW_SECONDS", "4.0")
    )
    CONTINUOUS_VIB_MIN_SAMPLES = int(
        os.environ.get("CONTINUOUS_VIB_MIN_SAMPLES", "4")
    )
    NORMAL_RECOVERY_THRESHOLD = float(
        os.environ.get("NORMAL_RECOVERY_THRESHOLD", "1.35")
    )
    NORMAL_RECOVERY_SECONDS = float(
        os.environ.get("NORMAL_RECOVERY_SECONDS", "4.0")
    )
    ROUGH_ROAD_COOLDOWN_SECONDS = float(
        os.environ.get("ROUGH_ROAD_COOLDOWN_SECONDS", "30.0")
    )
    VIDEO_RECORD_SECONDS = int(os.environ.get("VIDEO_RECORD_SECONDS", "5"))
    VIDEO_SAMPLE_FPS = float(os.environ.get("VIDEO_SAMPLE_FPS", "2.0"))

    # Phase 4 Crowd Confirmation
    CROWD_GROUP_RADIUS_METERS = float(
        os.environ.get("CROWD_GROUP_RADIUS_METERS", "25.0")
    )
    CROWD_PENDING_THRESHOLD = int(os.environ.get("CROWD_PENDING_THRESHOLD", "1"))
    CROWD_PARTIAL_THRESHOLD = int(os.environ.get("CROWD_PARTIAL_THRESHOLD", "2"))
    CROWD_CONFIRMED_THRESHOLD = int(os.environ.get("CROWD_CONFIRMED_THRESHOLD", "3"))
    CROWD_TIME_WINDOW_HOURS = float(os.environ.get("CROWD_TIME_WINDOW_HOURS", "720"))

    # Phase 5 SMS Gateway (Twilio + Demo Mode)
    TWILIO_ACCOUNT_SID = os.environ.get("TWILIO_ACCOUNT_SID", "").strip()
    TWILIO_AUTH_TOKEN = os.environ.get("TWILIO_AUTH_TOKEN", "").strip()
    TWILIO_FROM_NUMBER = os.environ.get("TWILIO_FROM_NUMBER", "").strip()
    ADMIN_PHONE_NUMBER = os.environ.get("ADMIN_PHONE_NUMBER", "").strip()
    SMS_DEMO_MODE = os.environ.get("SMS_DEMO_MODE", "true").lower() == "true"

    # Email Alert Fallback / Gateway (Gmail SMTP)
    EMAIL_ALERTS_ENABLED = os.environ.get("EMAIL_ALERTS_ENABLED", "false").lower() == "true"
    SMTP_HOST = os.environ.get("SMTP_HOST", "smtp.gmail.com").strip()
    SMTP_PORT = int(os.environ.get("SMTP_PORT", "465"))
    SMTP_USER = os.environ.get("SMTP_USER", "").strip()
    SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "").strip()
    ALERT_EMAIL_TO = os.environ.get("ALERT_EMAIL_TO", "").strip()

    # Phase 6 Ambulance Route Optimization
    ROUTING_PROVIDER = os.environ.get("ROUTING_PROVIDER", "demo").strip().lower()
    ROUTING_API_KEY = os.environ.get("ROUTING_API_KEY", "").strip()
    ROUTE_CORRIDOR_METERS = float(os.environ.get("ROUTE_CORRIDOR_METERS", "150.0"))
    ROUTE_WEIGHT_LOW = float(os.environ.get("ROUTE_WEIGHT_LOW", "0.5"))
    ROUTE_WEIGHT_MEDIUM = float(os.environ.get("ROUTE_WEIGHT_MEDIUM", "1.5"))
    ROUTE_WEIGHT_HIGH = float(os.environ.get("ROUTE_WEIGHT_HIGH", "3.5"))
    ROUTE_WEIGHT_CRITICAL = float(os.environ.get("ROUTE_WEIGHT_CRITICAL", "7.0"))
    ROUTE_CONFIRMED_MULTIPLIER = float(
        os.environ.get("ROUTE_CONFIRMED_MULTIPLIER", "1.25")
    )
