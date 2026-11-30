"""State-based MPU6050 vibration analyzer for SmartRoad-AI."""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from datetime import datetime, timedelta
from typing import Any

from extensions import db
from models import VehicleState

STATE_NORMAL = "NORMAL"
STATE_POTHOLE_EVENT = "POTHOLE_EVENT"
STATE_ROUGH_ROAD_ANALYSIS = "ROUGH_ROAD_ANALYSIS"


class VibrationStateManager:
    """Evaluates continuous vs. isolated vibration and manages per-vehicle road states."""

    def __init__(
        self,
        *,
        pothole_trigger_threshold: float = 1.5,
        continuous_threshold: float = 1.6,
        window_seconds: float = 4.0,
        min_samples: int = 4,
        recovery_threshold: float = 1.35,
        recovery_seconds: float = 4.0,
        cooldown_seconds: float = 30.0,
    ):
        self.pothole_trigger_threshold = pothole_trigger_threshold
        self.continuous_threshold = continuous_threshold
        self.window_seconds = window_seconds
        self.min_samples = min_samples
        self.recovery_threshold = recovery_threshold
        self.recovery_seconds = recovery_seconds
        self.cooldown_seconds = cooldown_seconds
        self._buffers: dict[str, deque[tuple[datetime, float]]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _get_or_create_vehicle_state(self, vehicle_id: str) -> VehicleState:
        row = db.session.get(VehicleState, vehicle_id)
        if row is None:
            row = VehicleState(
                vehicle_id=vehicle_id,
                current_state=STATE_NORMAL,
                last_condition="Normal road",
                last_acceleration=0.0,
                updated_at=datetime.utcnow(),
            )
            db.session.add(row)
            db.session.flush()
        return row

    def reset_vehicle(self, vehicle_id: str) -> dict[str, Any]:
        """Reset a vehicle back to NORMAL state and clear its sliding window."""
        with self._lock:
            self._buffers.pop(vehicle_id, None)
            row = self._get_or_create_vehicle_state(vehicle_id)
            row.current_state = STATE_NORMAL
            row.last_condition = "Normal road"
            row.last_acceleration = 0.0
            row.last_video_triggered_at = None
            row.normal_since = None
            row.updated_at = datetime.utcnow()
            db.session.commit()
            return self.serialize_state(row)

    @staticmethod
    def serialize_state(row: VehicleState) -> dict[str, Any]:
        return {
            "vehicle_id": row.vehicle_id,
            "current_state": row.current_state,
            "last_condition": row.last_condition,
            "last_acceleration": row.last_acceleration,
            "last_latitude": row.last_latitude,
            "last_longitude": row.last_longitude,
            "last_video_triggered_at": (
                row.last_video_triggered_at.isoformat()
                if row.last_video_triggered_at
                else None
            ),
            "normal_since": row.normal_since.isoformat() if row.normal_since else None,
            "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        }

    def process_samples(
        self,
        *,
        vehicle_id: str,
        samples: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Process one or more ordered MPU6050 readings for a vehicle."""
        if not samples:
            raise ValueError("At least one vibration sample is required.")

        with self._lock:
            row = self._get_or_create_vehicle_state(vehicle_id)
            buf = self._buffers[vehicle_id]

            should_record_video = False
            should_capture_pothole_image = False
            recovered_to_normal = False
            cooldown_active = False
            event_state = row.current_state
            window_avg = 0.0
            window_max = 0.0
            window_span = 0.0

            base_now = datetime.utcnow()

            for idx, sample in enumerate(samples):
                accel = float(sample["acceleration"])
                lat = sample.get("latitude")
                lng = sample.get("longitude")
                if "timestamp_offset_sec" in sample and sample["timestamp_offset_sec"] is not None:
                    ts = base_now + timedelta(seconds=float(sample["timestamp_offset_sec"]))
                elif "timestamp" in sample and sample["timestamp"]:
                    ts = datetime.fromisoformat(str(sample["timestamp"]).replace("Z", "+00:00")).replace(tzinfo=None)
                else:
                    ts = base_now + timedelta(milliseconds=idx * 10)

                if lat is not None:
                    row.last_latitude = float(lat)
                if lng is not None:
                    row.last_longitude = float(lng)
                row.last_acceleration = accel
                row.updated_at = ts

                buf.append((ts, accel))
                retention_cutoff = ts - timedelta(seconds=max(self.window_seconds * 4.0, 20.0))
                while buf and buf[0][0] < retention_cutoff:
                    buf.popleft()

                window_cutoff = ts - timedelta(seconds=self.window_seconds)
                recent = [(t, a) for (t, a) in buf if t >= window_cutoff]
                window_avg = sum(a for _, a in recent) / len(recent)
                window_max = max(a for _, a in recent)
                window_span = (recent[-1][0] - recent[0][0]).total_seconds() if len(recent) >= 2 else 0.0

                high_samples = [a for _, a in recent if a >= self.continuous_threshold]
                high_ratio = len(high_samples) / len(recent)
                continuous_triggered = (
                    len(recent) >= self.min_samples
                    and window_span >= (self.window_seconds * 0.75)
                    and high_ratio >= 0.75
                )

                if row.current_state == STATE_ROUGH_ROAD_ANALYSIS:
                    # Case D: monitor return to normal road
                    if accel <= self.recovery_threshold:
                        if row.normal_since is None:
                            row.normal_since = ts
                        elif (ts - row.normal_since).total_seconds() >= self.recovery_seconds:
                            row.current_state = STATE_NORMAL
                            row.last_condition = "Normal road"
                            row.normal_since = None
                            recovered_to_normal = True
                            event_state = STATE_NORMAL
                    else:
                        row.normal_since = None
                        event_state = STATE_ROUGH_ROAD_ANALYSIS
                else:
                    # Currently in NORMAL monitoring mode
                    if continuous_triggered:
                        in_cooldown = (
                            row.last_video_triggered_at is not None
                            and (ts - row.last_video_triggered_at).total_seconds()
                            < self.cooldown_seconds
                        )
                        row.current_state = STATE_ROUGH_ROAD_ANALYSIS
                        row.normal_since = None
                        event_state = STATE_ROUGH_ROAD_ANALYSIS
                        should_capture_pothole_image = False
                        if in_cooldown:
                            cooldown_active = True
                        else:
                            row.last_video_triggered_at = ts
                            should_record_video = True
                    elif accel >= self.pothole_trigger_threshold:
                        # Case B: isolated pothole/impact spike -> capture single frame
                        event_state = STATE_POTHOLE_EVENT
                        should_capture_pothole_image = True
                    else:
                        event_state = STATE_NORMAL

            if row.current_state == STATE_ROUGH_ROAD_ANALYSIS:
                should_capture_pothole_image = False

            db.session.commit()

            return {
                "vehicle_id": vehicle_id,
                "current_state": row.current_state,
                "event_state": event_state,
                "last_condition": row.last_condition,
                "last_acceleration": row.last_acceleration,
                "window_avg_acceleration": round(window_avg, 3),
                "window_max_acceleration": round(window_max, 3),
                "window_duration_sec": round(window_span, 2),
                "should_record_video": should_record_video,
                "should_capture_pothole_image": should_capture_pothole_image,
                "suppress_pothole_images": row.current_state == STATE_ROUGH_ROAD_ANALYSIS,
                "cooldown_active": cooldown_active,
                "recovered_to_normal": recovered_to_normal,
                "latitude": row.last_latitude,
                "longitude": row.last_longitude,
            }
