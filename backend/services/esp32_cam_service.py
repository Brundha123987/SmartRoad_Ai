"""Modular ESP32-CAM snapshot capture helper."""

from __future__ import annotations

import logging
from pathlib import Path

import requests

logger = logging.getLogger(__name__)


class Esp32CamUnavailableError(RuntimeError):
    """Raised when ESP32-CAM is unconfigured, offline, or returns an invalid frame."""


def capture_snapshot_from_esp32_cam(
    capture_url: str,
    destination_path: Path,
    timeout_seconds: int = 5,
) -> Path:
    """Fetch a single JPEG frame from the ESP32-CAM HTTP capture endpoint."""
    if not capture_url:
        raise Esp32CamUnavailableError(
            "ESP32_CAM_CAPTURE_URL is not configured. Upload an image file in Simulation Mode "
            "or set ESP32_CAM_CAPTURE_URL (e.g. http://<esp32-cam-ip>/capture) in .env."
        )

    try:
        response = requests.get(capture_url, timeout=timeout_seconds)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise Esp32CamUnavailableError(
            f"Unable to reach ESP32-CAM at {capture_url}: {exc}"
        ) from exc

    content_type = (response.headers.get("Content-Type") or "").lower()
    if content_type and "image" not in content_type and "octet-stream" not in content_type:
        raise Esp32CamUnavailableError(
            f"ESP32-CAM returned unexpected content type '{content_type}' instead of an image."
        )

    if not response.content:
        raise Esp32CamUnavailableError("ESP32-CAM returned an empty image payload.")

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    destination_path.write_bytes(response.content)
    logger.info("Captured ESP32-CAM snapshot (%d bytes) to %s", len(response.content), destination_path)
    return destination_path
