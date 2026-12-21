"""SQLAlchemy database models for SmartRoad-AI."""

from datetime import datetime
from extensions import db


class Detection(db.Model):
    """Pothole / road impact event detected by vibration, camera, or both."""

    __tablename__ = "detection"

    id = db.Column(db.Integer, primary_key=True)
    vehicle_id = db.Column(db.String(50), nullable=False)
    latitude = db.Column(db.Float, nullable=False)
    longitude = db.Column(db.Float, nullable=False)
    acceleration = db.Column(db.Float, nullable=False, default=0.0)
    severity = db.Column(db.String(20), nullable=False)
    ai_confidence = db.Column(db.Float)
    detected_at = db.Column(db.DateTime, default=datetime.utcnow)

    # Phase 2 additions (nullable so all legacy rows remain intact)
    detection_method = db.Column(db.String(20), default="VIBRATION")
    image_path = db.Column(db.String(255))
    annotated_image_path = db.Column(db.String(255))
    bbox_json = db.Column(db.Text)
    status_label = db.Column(db.String(60))
    cluster_id = db.Column(db.Integer, db.ForeignKey("pothole_clusters.id"))


class PotholeCluster(db.Model):
    """Aggregated physical pothole hazard grouped by GPS proximity and confirmed by vehicles."""

    __tablename__ = "pothole_clusters"

    id = db.Column(db.Integer, primary_key=True)
    centroid_latitude = db.Column(db.Float, nullable=False, index=True)
    centroid_longitude = db.Column(db.Float, nullable=False, index=True)
    severity = db.Column(db.String(20), nullable=False, default="LOW")
    confirmation_status = db.Column(
        db.String(30), nullable=False, default="PENDING", index=True
    )
    unique_vehicle_count = db.Column(db.Integer, nullable=False, default=1)
    total_reports = db.Column(db.Integer, nullable=False, default=1)
    max_ai_confidence = db.Column(db.Float)
    avg_ai_confidence = db.Column(db.Float)
    detection_methods_json = db.Column(db.Text)
    vehicles_json = db.Column(db.Text)
    first_detected_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_detected_at = db.Column(db.DateTime, default=datetime.utcnow)
    sms_sent = db.Column(db.Boolean, nullable=False, default=False)
    sms_sent_at = db.Column(db.DateTime)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow)


class SmsNotification(db.Model):
    """Stores administrator SMS alerts (live Twilio or safe Demo Mode) for confirmed potholes."""

    __tablename__ = "sms_notifications"

    id = db.Column(db.Integer, primary_key=True)
    cluster_id = db.Column(
        db.Integer, db.ForeignKey("pothole_clusters.id", ondelete="SET NULL"), index=True
    )
    recipient = db.Column(db.String(40), nullable=False)
    message_body = db.Column(db.Text, nullable=False)
    severity = db.Column(db.String(20), nullable=False)
    confirmation_count = db.Column(db.Integer, nullable=False, default=0)
    latitude = db.Column(db.Float)
    longitude = db.Column(db.Float)
    status = db.Column(db.String(30), nullable=False)
    demo_mode = db.Column(db.Boolean, nullable=False, default=True)
    provider = db.Column(db.String(40), nullable=False, default="twilio_demo")
    provider_message_sid = db.Column(db.String(80))
    error_message = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class AmbulanceRouteLog(db.Model):
    """Stores ambulance route optimization queries and recommended route summary."""

    __tablename__ = "ambulance_route_logs"

    id = db.Column(db.Integer, primary_key=True)
    origin_label = db.Column(db.String(120), nullable=False)
    destination_label = db.Column(db.String(120), nullable=False)
    origin_latitude = db.Column(db.Float, nullable=False)
    origin_longitude = db.Column(db.Float, nullable=False)
    destination_latitude = db.Column(db.Float, nullable=False)
    destination_longitude = db.Column(db.Float, nullable=False)
    routing_mode = db.Column(db.String(30), nullable=False, default="demo")
    recommended_route_name = db.Column(db.String(120), nullable=False)
    recommended_travel_min = db.Column(db.Float, nullable=False)
    recommended_risk_penalty = db.Column(db.Float, nullable=False)
    recommended_cost = db.Column(db.Float, nullable=False)
    explanation = db.Column(db.Text)
    comparison_json = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class ImageAnalysis(db.Model):
    """Stores every road image inspected by YOLOv12, including No Pothole Detected."""

    __tablename__ = "image_analyses"

    id = db.Column(db.Integer, primary_key=True)
    vehicle_id = db.Column(db.String(50), nullable=False, default="SIM_UPLOAD")
    source_mode = db.Column(db.String(20), nullable=False, default="upload")
    latitude = db.Column(db.Float)
    longitude = db.Column(db.Float)
    pothole_detected = db.Column(db.Boolean, nullable=False, default=False)
    pothole_count = db.Column(db.Integer, nullable=False, default=0)
    max_confidence = db.Column(db.Float)
    severity = db.Column(db.String(20))
    status_label = db.Column(db.String(60), nullable=False)
    original_image_path = db.Column(db.String(255), nullable=False)
    annotated_image_path = db.Column(db.String(255), nullable=False)
    detections_json = db.Column(db.Text)
    linked_detection_id = db.Column(db.Integer, db.ForeignKey("detection.id"))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class VehicleState(db.Model):
    """Tracks current vibration state machine status per vehicle."""

    __tablename__ = "vehicle_states"

    vehicle_id = db.Column(db.String(50), primary_key=True)
    current_state = db.Column(db.String(30), nullable=False, default="NORMAL")
    last_condition = db.Column(db.String(80), nullable=False, default="Normal road")
    last_acceleration = db.Column(db.Float, default=0.0)
    last_latitude = db.Column(db.Float)
    last_longitude = db.Column(db.Float)
    last_video_triggered_at = db.Column(db.DateTime)
    normal_since = db.Column(db.DateTime)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow)


class RoadConditionEvent(db.Model):
    """Stores 5-second rough-road video analysis events and classifications."""

    __tablename__ = "road_condition_events"

    id = db.Column(db.Integer, primary_key=True)
    vehicle_id = db.Column(db.String(50), nullable=False, index=True)
    state = db.Column(db.String(30), nullable=False, default="ROUGH_ROAD_ANALYSIS")
    road_condition = db.Column(db.String(80), nullable=False)
    alert_message = db.Column(db.String(255))
    latitude = db.Column(db.Float)
    longitude = db.Column(db.Float)
    avg_acceleration = db.Column(db.Float)
    max_acceleration = db.Column(db.Float)
    vibration_duration_sec = db.Column(db.Float)
    video_path = db.Column(db.String(255))
    preview_image_path = db.Column(db.String(255))
    video_duration_sec = db.Column(db.Float)
    frames_analyzed = db.Column(db.Integer, default=0)
    potholes_in_video = db.Column(db.Integer, default=0)
    cracks_in_video = db.Column(db.Integer, default=0)
    camera_available = db.Column(db.Boolean, nullable=False, default=True)
    analysis_summary_json = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class SensorReading(db.Model):
    """Stores raw MPU6050 + GPS telemetry packets streamed from the ESP32 car node."""

    __tablename__ = "sensor_readings"

    id = db.Column(db.Integer, primary_key=True)
    vehicle_id = db.Column(db.String(50), nullable=False, index=True, default="ESP32-01")
    mpu_connected = db.Column(db.Boolean, nullable=False, default=True)
    accel_x = db.Column(db.Float, nullable=False, default=0.0)
    accel_y = db.Column(db.Float, nullable=False, default=0.0)
    accel_z = db.Column(db.Float, nullable=False, default=0.0)
    total_accel = db.Column(db.Float, nullable=False, default=0.0)
    gyro_x = db.Column(db.Float, nullable=False, default=0.0)
    gyro_y = db.Column(db.Float, nullable=False, default=0.0)
    gyro_z = db.Column(db.Float, nullable=False, default=0.0)
    temperature = db.Column(db.Float)
    gps_valid = db.Column(db.Boolean, nullable=False, default=False)
    latitude = db.Column(db.Float)
    longitude = db.Column(db.Float)
    satellites = db.Column(db.Integer)
    speed_kmph = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
