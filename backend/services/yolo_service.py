"""YOLOv12 road-damage and pothole (D40) image detection service."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import cv2

logger = logging.getLogger(__name__)

# RDD2022 class mapping
RDD_CLASS_DESCRIPTIONS = {
    "D00": "Longitudinal Crack",
    "D10": "Transverse Crack",
    "D20": "Alligator Crack",
    "D40": "Pothole",
    "REPAIR": "Road Repair",
}

POTHOLE_CLASS_CODE = "D40"


def confidence_to_severity(confidence: float) -> str:
    """Map AI pothole confidence score to severity level."""
    if confidence >= 0.75:
        return "HIGH"
    if confidence >= 0.50:
        return "MEDIUM"
    return "LOW"


def _lane_position(x1: float, x2: float, image_width: int) -> str:
    """Estimate horizontal position of a pothole in the camera frame."""
    if image_width <= 0:
        return "unknown"
    center_ratio = ((x1 + x2) / 2.0) / float(image_width)
    if center_ratio < 0.35:
        return "left"
    if center_ratio > 0.65:
        return "right"
    return "center"


class YoloPotholeDetector:
    """Thread-safe lazy loader and inference wrapper for the YOLOv12s model."""

    def __init__(self, model_path: Path, conf_threshold: float = 0.25, imgsz: int = 640):
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            if not self.model_path.exists():
                raise FileNotFoundError(f"YOLOv12 model weights not found: {self.model_path}")

            try:
                # Pre-import torch._dynamo.utils before torchvision to avoid a PyTorch 2.14 circular import.
                import torch._dynamo.utils  # noqa: F401
                import torchvision  # noqa: F401
                from ultralytics import YOLO
            except Exception as exc:
                raise RuntimeError(
                    f"Unable to import ultralytics/PyTorch for YOLOv12 inference: {exc}"
                ) from exc

            logger.info("Loading YOLOv12 model from %s", self.model_path)
            self._model = YOLO(str(self.model_path))
            return self._model

    def detect_image(
        self,
        input_image_path: Path,
        annotated_output_path: Path,
        conf_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Run YOLOv12 inference on an image file, draw bounding boxes, and return results."""
        image = cv2.imread(str(input_image_path))
        if image is None:
            raise ValueError(f"Uploaded file is not a readable image: {input_image_path.name}")
        return self.detect_frame(
            frame=image,
            annotated_output_path=annotated_output_path,
            conf_threshold=conf_threshold,
            source=str(input_image_path),
        )

    def detect_frame(
        self,
        frame,
        annotated_output_path: Path | None = None,
        conf_threshold: float | None = None,
        source: Any = None,
    ) -> dict[str, Any]:
        """Run YOLOv12 inference on an in-memory BGR frame and optionally save an annotated image."""
        if frame is None:
            raise ValueError("Input frame is empty.")

        height, width = frame.shape[:2]
        model = self._get_model()
        conf = self.conf_threshold if conf_threshold is None else float(conf_threshold)

        predict_source = source if source is not None else frame
        results = model.predict(
            source=predict_source,
            conf=conf,
            imgsz=self.imgsz,
            verbose=False,
        )

        pothole_detections: list[dict[str, Any]] = []
        other_damages: list[dict[str, Any]] = []

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                raw_name = str(model.names.get(class_id, class_id))
                class_code = raw_name.upper()
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]

                entry = {
                    "class_code": raw_name,
                    "class_label": RDD_CLASS_DESCRIPTIONS.get(class_code, raw_name),
                    "confidence": round(confidence, 4),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "frame_position": _lane_position(x1, x2, width),
                }

                if class_code == POTHOLE_CLASS_CODE:
                    entry["severity"] = confidence_to_severity(confidence)
                    pothole_detections.append(entry)
                else:
                    other_damages.append(entry)

        if annotated_output_path is not None:
            annotated = frame.copy()
            self._draw_annotations(annotated, pothole_detections, other_damages)
            annotated_output_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(annotated_output_path), annotated):
                raise RuntimeError(f"Failed to save annotated image to {annotated_output_path}")

        if pothole_detections:
            max_confidence = max(item["confidence"] for item in pothole_detections)
            severity = confidence_to_severity(max_confidence)
            status_label = "Pothole Detected"
            pothole_detected = True
        else:
            max_confidence = None
            severity = None
            status_label = "No Pothole Detected"
            pothole_detected = False

        return {
            "pothole_detected": pothole_detected,
            "status_label": status_label,
            "pothole_count": len(pothole_detections),
            "max_confidence": round(max_confidence, 4) if max_confidence is not None else None,
            "severity": severity,
            "potholes": pothole_detections,
            "other_road_damages": other_damages,
            "image_width": width,
            "image_height": height,
        }

    @staticmethod
    def _draw_annotations(
        canvas,
        potholes: list[dict[str, Any]],
        other_damages: list[dict[str, Any]],
    ) -> None:
        """Draw crisp bounding boxes, labels, and confidence scores onto the image."""
        height, width = canvas.shape[:2]
        scale = max(0.5, min(1.2, width / 900.0))
        thickness = max(2, int(round(width / 320.0)))

        # Draw secondary road damages lightly so potholes stand out clearly
        for item in other_damages:
            x1, y1, x2, y2 = [int(round(v)) for v in item["bbox"]]
            color = (180, 140, 50)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, max(1, thickness - 1))
            label = f"{item['class_code']} {item['confidence']:.2f}"
            cv2.putText(
                canvas,
                label,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale * 0.85,
                color,
                max(1, thickness - 1),
                cv2.LINE_AA,
            )

        # Draw pothole (D40) boxes matching the project's bright teal style
        for item in potholes:
            x1, y1, x2, y2 = [int(round(v)) for v in item["bbox"]]
            box_color = (167, 186, 15)  # BGR teal-cyan
            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, thickness + 1)

            label = f"D40 Pothole {item['confidence']:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, scale, max(2, thickness)
            )
            label_top = max(0, y1 - text_h - baseline - 8)
            cv2.rectangle(
                canvas,
                (x1, label_top),
                (x1 + text_w + 10, label_top + text_h + baseline + 8),
                box_color,
                -1,
            )
            cv2.putText(
                canvas,
                label,
                (x1 + 5, label_top + text_h + 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (18, 26, 38),
                max(1, thickness),
                cv2.LINE_AA,
            )

        if not potholes:
            banner = "No Pothole Detected"
            (text_w, text_h), baseline = cv2.getTextSize(
                banner, cv2.FONT_HERSHEY_SIMPLEX, scale, 2
            )
            cv2.rectangle(
                canvas,
                (14, 14),
                (28 + text_w, 26 + text_h + baseline),
                (38, 138, 42),
                -1,
            )
            cv2.putText(
                canvas,
                banner,
                (21, 20 + text_h),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
