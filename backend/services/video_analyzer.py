"""5-second rough-road video recording and AI/computer-vision road surface classifier."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests

from services.esp32_cam_service import Esp32CamUnavailableError
from services.yolo_service import YoloPotholeDetector

logger = logging.getLogger(__name__)

POOR_ROAD_ALERT_MESSAGE = (
    "Poor Road Condition Detected — Continuous vibration and rough road surface observed."
)

CONDITION_ROUGH_DAMAGED = "Rough or damaged road"
CONDITION_UNPAVED_OFFROAD = "Unpaved/off-road surface"
CONDITION_GRAVEL_UNEVEN = "Gravel or uneven surface"
CONDITION_NORMAL_OTHER_SOURCE = "Normal road with another possible source of vibration"
CONDITION_UNKNOWN = "Unknown road condition"

POOR_CONDITIONS = {
    CONDITION_ROUGH_DAMAGED,
    CONDITION_UNPAVED_OFFROAD,
    CONDITION_GRAVEL_UNEVEN,
}


def record_esp32_cam_clip(
    capture_url: str,
    output_video_path: Path,
    duration_seconds: int = 5,
    target_fps: float = 4.0,
    timeout_seconds: int = 3,
) -> Path:
    """Capture frames from ESP32-CAM over ~duration_seconds and write an MP4 clip."""
    if not capture_url:
        raise Esp32CamUnavailableError(
            "ESP32_CAM_CAPTURE_URL is not configured; cannot record live camera video."
        )

    frames: list[np.ndarray] = []
    start = time.monotonic()
    frame_interval = 1.0 / max(1.0, target_fps)

    while (time.monotonic() - start) < float(duration_seconds):
        iter_start = time.monotonic()
        try:
            resp = requests.get(capture_url, timeout=timeout_seconds)
            resp.raise_for_status()
            arr = np.frombuffer(resp.content, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                frames.append(frame)
        except requests.RequestException as exc:
            logger.warning("ESP32-CAM frame fetch failed during video recording: %s", exc)
            if not frames:
                raise Esp32CamUnavailableError(
                    f"ESP32-CAM unreachable while recording {duration_seconds}s video: {exc}"
                ) from exc
            break

        sleep_for = frame_interval - (time.monotonic() - iter_start)
        if sleep_for > 0:
            time.sleep(sleep_for)

    if not frames:
        raise Esp32CamUnavailableError("No valid frames captured from ESP32-CAM.")

    height, width = frames[0].shape[:2]
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video_path), fourcc, float(target_fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Unable to initialize VideoWriter for {output_video_path}")

    try:
        for frame in frames:
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height))
            writer.write(frame)
    finally:
        writer.release()

    return output_video_path


def _extract_surface_metrics(frame: np.ndarray) -> dict[str, float]:
    """Compute road-surface visual cues from the lower 65% road region of a BGR frame."""
    h, w = frame.shape[:2]
    roi = frame[int(h * 0.35) :, :]
    if roi.size == 0:
        roi = frame

    resized = cv2.resize(roi, (320, 180))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, 50, 150)
    edge_density = float(np.count_nonzero(edges)) / float(edges.size)

    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))

    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    h_chan, s_chan, v_chan = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Earth/mud/dirt/dry-unpaved tones (warm orange-brown-tan hues with noticeable saturation)
    earth_mask = (h_chan >= 5) & (h_chan <= 32) & (s_chan >= 42) & (v_chan >= 40)
    earth_ratio = float(np.count_nonzero(earth_mask)) / float(earth_mask.size)

    # Neutral gray/charcoal paved asphalt check
    asphalt_mask = (s_chan <= 45) & (v_chan >= 35) & (v_chan <= 185)
    asphalt_ratio = float(np.count_nonzero(asphalt_mask)) / float(asphalt_mask.size)

    return {
        "edge_density": edge_density,
        "laplacian_var": laplacian_var,
        "brightness": brightness,
        "earth_ratio": earth_ratio,
        "asphalt_ratio": asphalt_ratio,
    }


def _classify_road_surface(
    *,
    frames_analyzed: int,
    potholes_count: int,
    cracks_count: int,
    avg_edge_density: float,
    avg_laplacian_var: float,
    avg_earth_ratio: float,
    avg_asphalt_ratio: float,
    avg_brightness: float,
    avg_acceleration: float,
) -> tuple[str, str]:
    """Combine camera visual features + YOLOv12 detections + vibration into a road condition."""
    if frames_analyzed == 0 or avg_brightness < 12.0:
        return (
            CONDITION_UNKNOWN,
            "Video frames unavailable or too dark to determine road surface reliably.",
        )

    total_damage = potholes_count + cracks_count

    # 1. Explicit YOLOv12 road-damage evidence across frames
    if potholes_count >= 2 or cracks_count >= 3 or (total_damage >= 2 and avg_laplacian_var >= 180.0):
        return (CONDITION_ROUGH_DAMAGED, POOR_ROAD_ALERT_MESSAGE)

    # 2. Earth/unpaved off-road surface with high surface irregularity
    if avg_earth_ratio >= 0.30 and (avg_laplacian_var >= 160.0 or avg_edge_density >= 0.08):
        return (CONDITION_UNPAVED_OFFROAD, POOR_ROAD_ALERT_MESSAGE)

    # 3. Gravel / heavily uneven stony texture (high edge density + high variance, lower smooth asphalt)
    if (avg_edge_density >= 0.13 and avg_laplacian_var >= 280.0) or (
        avg_edge_density >= 0.09 and avg_laplacian_var >= 220.0 and avg_asphalt_ratio < 0.70
    ):
        return (CONDITION_GRAVEL_UNEVEN, POOR_ROAD_ALERT_MESSAGE)

    # 4. Visually smooth paved road with no/minimal damage despite continuous vibration
    if total_damage == 0 and avg_edge_density < 0.085 and avg_laplacian_var < 220.0 and avg_earth_ratio < 0.25:
        return (
            CONDITION_NORMAL_OTHER_SOURCE,
            "Continuous vibration observed, but camera shows a normal paved road (possible vehicle/suspension or non-road vibration).",
        )

    # 5. Moderate damage / borderline surface
    if total_damage >= 1 and avg_acceleration >= 1.6:
        return (CONDITION_ROUGH_DAMAGED, POOR_ROAD_ALERT_MESSAGE)

    return (
        CONDITION_UNKNOWN,
        "Road surface evidence is inconclusive; classified as Unknown road condition.",
    )


def analyze_road_video(
    *,
    video_path: Path,
    yolo_detector: YoloPotholeDetector,
    preview_output_path: Path,
    avg_acceleration: float = 0.0,
    max_acceleration: float = 0.0,
    sample_fps: float = 2.0,
) -> dict[str, Any]:
    """Analyze a ~5-second road video using YOLOv12 + OpenCV road texture/color analysis."""
    if not video_path.exists():
        return {
            "camera_available": False,
            "road_condition": CONDITION_UNKNOWN,
            "alert_message": "Video file missing; cannot classify road surface from vibration alone.",
            "video_duration_sec": 0.0,
            "frames_analyzed": 0,
            "potholes_in_video": 0,
            "cracks_in_video": 0,
            "metrics": {},
        }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            "camera_available": False,
            "road_condition": CONDITION_UNKNOWN,
            "alert_message": "Unable to open video file; classified as Unknown road condition.",
            "video_duration_sec": 0.0,
            "frames_analyzed": 0,
            "potholes_in_video": 0,
            "cracks_in_video": 0,
            "metrics": {},
        }

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps <= 0 or fps > 120:
            fps = 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = round(frame_count / fps, 2) if frame_count > 0 else 0.0
        step = max(1, int(round(fps / max(0.5, sample_fps))))

        metrics_list: list[dict[str, float]] = []
        total_potholes = 0
        total_cracks = 0
        best_frame = None
        best_yolo_res = None
        best_score = -1

        idx = 0
        max_frames_to_analyze = 12
        while len(metrics_list) < max_frames_to_analyze:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                m = _extract_surface_metrics(frame)
                metrics_list.append(m)

                yolo_res = yolo_detector.detect_frame(frame=frame, annotated_output_path=None)
                p_count = int(yolo_res["pothole_count"])
                c_count = len(yolo_res["other_road_damages"])
                total_potholes += p_count
                total_cracks += c_count

                frame_score = p_count * 10 + c_count * 3
                if best_frame is None or frame_score > best_score:
                    best_score = frame_score
                    best_frame = frame.copy()
                    best_yolo_res = yolo_res
            idx += 1

        if duration_sec == 0.0 and idx > 0:
            duration_sec = round(idx / fps, 2)
    finally:
        cap.release()

    if not metrics_list:
        return {
            "camera_available": False,
            "road_condition": CONDITION_UNKNOWN,
            "alert_message": "Video contained no readable frames; classified as Unknown road condition.",
            "video_duration_sec": 0.0,
            "frames_analyzed": 0,
            "potholes_in_video": 0,
            "cracks_in_video": 0,
            "metrics": {},
        }

    n = float(len(metrics_list))
    avg_edge = sum(m["edge_density"] for m in metrics_list) / n
    avg_lap = sum(m["laplacian_var"] for m in metrics_list) / n
    avg_earth = sum(m["earth_ratio"] for m in metrics_list) / n
    avg_asphalt = sum(m["asphalt_ratio"] for m in metrics_list) / n
    avg_bright = sum(m["brightness"] for m in metrics_list) / n

    road_condition, alert_message = _classify_road_surface(
        frames_analyzed=len(metrics_list),
        potholes_count=total_potholes,
        cracks_count=total_cracks,
        avg_edge_density=avg_edge,
        avg_laplacian_var=avg_lap,
        avg_earth_ratio=avg_earth,
        avg_asphalt_ratio=avg_asphalt,
        avg_brightness=avg_bright,
        avg_acceleration=avg_acceleration,
    )

    if best_frame is not None and best_yolo_res is not None:
        yolo_detector._draw_annotations(
            best_frame,
            best_yolo_res["potholes"],
            best_yolo_res["other_road_damages"],
        )
        # Overlay road condition label clearly at top-left
        cv2.rectangle(best_frame, (12, 12), (min(best_frame.shape[1] - 12, 620), 54), (16, 26, 44), -1)
        cv2.putText(
            best_frame,
            f"Road: {road_condition}",
            (22, 41),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (128, 229, 215),
            2,
            cv2.LINE_AA,
        )
        preview_output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(preview_output_path), best_frame)

    return {
        "camera_available": True,
        "road_condition": road_condition,
        "alert_message": alert_message,
        "is_poor_road": road_condition in POOR_CONDITIONS,
        "video_duration_sec": duration_sec,
        "frames_analyzed": len(metrics_list),
        "potholes_in_video": total_potholes,
        "cracks_in_video": total_cracks,
        "avg_acceleration": avg_acceleration,
        "max_acceleration": max_acceleration,
        "metrics": {
            "avg_edge_density": round(avg_edge, 4),
            "avg_laplacian_var": round(avg_lap, 2),
            "avg_earth_ratio": round(avg_earth, 4),
            "avg_asphalt_ratio": round(avg_asphalt, 4),
            "avg_brightness": round(avg_bright, 2),
        },
    }
