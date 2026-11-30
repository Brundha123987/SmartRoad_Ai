
from pathlib import Path
import requests
from ultralytics import YOLO

# Find the SmartRoad-AI project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load the YOLO road-damage model
MODEL_PATH = PROJECT_ROOT / "ai" / "yolo12s_RDD2022_best.pt"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model = YOLO(str(MODEL_PATH))

# Load the sample road image
IMAGE_PATH = PROJECT_ROOT / "dataset" / "road.jpg"

if not IMAGE_PATH.exists():
    raise FileNotFoundError(
        f"Road image not found: {IMAGE_PATH}"
    )

# Run YOLO detection
results = model.predict(
    source=str(IMAGE_PATH),
    conf=0.25,
    save=True
)

print("\nDetection completed!")

detection_count = 0

for result in results:
    print("\nDetected objects:")

    for box in result.boxes:
        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        class_name = model.names[class_id]

        print(
            f"Class: {class_name}, "
            f"Confidence: {confidence:.2f}"
        )

        # Process the D40 class only
        if str(class_name).upper() != "D40":
            continue

        detection_count += 1

        # Example severity rule based on confidence
        if confidence >= 0.75:
            severity = "HIGH"
        elif confidence >= 0.50:
            severity = "MEDIUM"
        else:
            severity = "LOW"

        print(f"Severity: {severity}")

        # TEST VALUES ONLY.
        # Replace these with real GPS and MPU6050 readings
        # when the ESP32 hardware is integrated.
        data = {
            "vehicle_id": "AI_TEST_V001",
            "latitude": 12.9716,
            "longitude": 77.5946,
            "acceleration": 2.60,
            "severity": severity,
            "ai_confidence": confidence
        }

        # Send detection to the Flask backend
        try:
            response = requests.post(
                "http://127.0.0.1:5000/api/detection",
                json=data,
                timeout=10
            )

            print("HTTP status:", response.status_code)
            print("Backend response:", response.text)

            response.raise_for_status()

        except requests.RequestException as error:
            print("Failed to send detection:", error)

if detection_count == 0:
    print("No D40 detections found in the image.")
else:
    print(f"\nTotal D40 detections: {detection_count}")

