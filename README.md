# SmartRoad-AI — IoT & YOLOv12 Road Intelligence System

An end-to-end IoT, Computer Vision, and Geospatial Road-Intelligence platform that detects potholes and rough road surfaces using **ESP32 + MPU6050 + NEO-6M GPS + ESP32-CAM**, verifies damage with **YOLOv12 (RDD2022)**, crowd-confirms hazards across multiple vehicles, dispatches **SMS / Gmail Email alerts**, and optimizes **ambulance routing** around severe road damage.

- **GitHub Repository:** https://github.com/Brundha123987/SmartRoad_Ai
- **Static Dashboard Preview (GitHub Pages):** https://brundha123987.github.io/SmartRoad_Ai/

> **Note on GitHub Pages:** GitHub Pages serves the static frontend UI (`dashboard/index.html`). To use live AI inference, database storage, hardware telemetry, and email/SMS alerts, run the Flask backend (`backend/app.py`) locally or on a Python host.

---

## System Architecture

```
┌─────────────────────────┐       Wi-Fi (HTTP JSON)       ┌──────────────────────────────────┐
│  ESP32 DevKit V1        │ ────────────────────────────► │  Flask Backend (backend/app.py)  │
│  • MPU6050 (I2C 21/22)  │                               │  • YOLOv12s RDD2022 Inference    │
│  • NEO-6M GPS (16/17)   │                               │  • Rough-Road Video Analyzer     │
└───────────┬─────────────┘                               │  • GPS Crowd-Clustering (25 m)   │
            │ UART1 (25/26)                               │  • Twilio SMS / Gmail SMTP       │
            ▼                                             │  • Ambulance Route Optimizer     │
┌─────────────────────────┐   HTTP Snapshot / Stream      │  • SQLite / MySQL (SQLAlchemy)   │
│  AI-Thinker ESP32-CAM   │ ◄──────────────────────────── └────────────────┬─────────────────┘
│  • /capture & /stream   │                                                │
└─────────────────────────┘                                                ▼
                                                          ┌──────────────────────────────────┐
                                                          │  SmartRoad AI Web Dashboard      │
                                                          │  http://127.0.0.1:5000/dashboard │
                                                          └──────────────────────────────────┘
```

---

## Key Features

1. **Dual-Mode Operation (Simulation & Real Hardware):**
   - **Simulation Mode:** Upload road images or 5-second videos directly from the web dashboard without hardware.
   - **Hardware Mode:** MPU6050 vibration spikes (`>= 1.5g`) trigger `POST /api/vibration-capture`, pulling a live snapshot from `ESP32_CAM_CAPTURE_URL` and verifying it with YOLOv12.
2. **YOLOv12s Road-Damage Detection (`ai/yolo12s_RDD2022_best.pt`):**
   - Detects RDD2022 classes (`D00` Longitudinal Crack, `D10` Transverse Crack, `D20` Alligator Crack, `D40` Pothole, `REPAIR`) with confidence scoring, severity mapping (`LOW` / `MEDIUM` / `HIGH`), and lane position estimation (`left`, `center`, `right`).
3. **Continuous Vibration & Rough-Road Video Analysis:**
   - Sustained vibration above `CONTINUOUS_VIB_THRESHOLD` switches vehicle state to `ROUGH_ROAD_ANALYSIS` and analyzes a 5-second video clip.
4. **GPS Crowd Confirmation:**
   - Groups nearby detections within `25.0 m` (`CROWD_GROUP_RADIUS_METERS`) into `PotholeCluster` records: `CROWD_PENDING` (1) &rarr; `CROWD_PARTIAL` (2) &rarr; `CROWD_CONFIRMED` (3+ unique vehicles).
5. **Automated Alerts (Twilio SMS + Gmail SMTP Email):**
   - Dispatches at most one alert per `CROWD_CONFIRMED` cluster with severity, confirmation count, and a direct Google Maps link.
   - Supports **Twilio Live SMS**, **Gmail SMTP Email Alerts** (`EMAIL_ALERTS_ENABLED=true`), and safe **Demo Mode** logging.
6. **Ambulance Route Optimization:**
   - Evaluates candidate routes against active/confirmed pothole clusters within a `150 m` corridor weighted by severity.

---

## Project Structure

```text
SmartRoad-AI/
├── ai/
│   ├── yolo12s_RDD2022_best.pt     # Trained YOLOv12s weights (RDD2022)
│   ├── pothole_detection.py
│   └── image_processing.py
├── backend/
│   ├── app.py                      # Main Flask application & API routes
│   ├── config.py                   # Environment configuration loader
│   ├── db_migrate.py               # Non-destructive SQLAlchemy schema sync
│   ├── extensions.py               # Flask-SQLAlchemy instance
│   ├── models.py                   # DB models (Detection, PotholeCluster, SmsNotification, etc.)
│   ├── services/
│   │   ├── yolo_service.py         # YOLOv12 inference & annotation
│   │   ├── detection_service.py    # Vibration + camera verification pipeline
│   │   ├── esp32_cam_service.py    # ESP32-CAM snapshot fetcher
│   │   ├── vibration_analyzer.py   # Continuous vibration state machine
│   │   ├── video_analyzer.py       # 5-second road video frame sampler
│   │   ├── crowd_service.py        # GPS clustering & crowd confirmation
│   │   ├── sms_service.py          # Twilio SMS + Gmail SMTP alert dispatcher
│   │   └── route_service.py        # Ambulance route scoring & optimization
│   ├── test_image_upload.html
│   └── test_vibration_road.html
├── dashboard/
│   └── index.html                  # SmartRoad AI web dashboard
├── database/
│   └── migrations/                 # SQL migration scripts (001–006, including sensor_readings)
├── esp32/
│   ├── smartroad_node.ino          # ESP32 DevKit V1 firmware
│   ├── smartroad_dabble_car/       # Dabble Bluetooth car + MPU6050 + GPS telemetry node
│   │   └── smartroad_dabble_car.ino
│   ├── config.example.h            # Hardware config template
│   └── README.md                   # Hardware integration guide
├── tests/
│   ├── run_all_tests.py            # Automated test runner
│   └── test_phase*.py              # Phase 2–7 test suites
├── .env.example                    # Environment variable template
├── index.html                      # GitHub Pages redirect to dashboard/index.html
└── README.md
```

---

## Quick Start (Local Backend)

### 1. Install Dependencies
```bash
python3 -m pip install flask flask-sqlalchemy requests opencv-python pillow numpy
# Optional (required for YOLOv12 image/video inference):
python3 -m pip install ultralytics
# Optional (only if using MySQL instead of SQLite):
python3 -m pip install pymysql
```

### 2. Configure Environment
Copy `.env.example` to `.env` and edit as needed:
```bash
cp .env.example .env
```

Key settings in `.env`:
- **Database:** Use MySQL (`mysql+pymysql://user:pass@localhost/smartroad`) or SQLite (`sqlite:///smartroad_local.db`).
- **ESP32-CAM:** Set `ESP32_CAM_CAPTURE_URL=http://<esp32-cam-ip>/capture` for live hardware snapshots (leave blank for Simulation Mode).
- **Alerts:**
  - For **Gmail Email Alerts**: set `EMAIL_ALERTS_ENABLED=true`, `SMTP_USER`, `SMTP_PASSWORD` (16-char Google App Password), and `ALERT_EMAIL_TO`.
  - For **Twilio Live SMS**: set `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_FROM_NUMBER`, `ADMIN_PHONE_NUMBER`, and `SMS_DEMO_MODE=false`.

### 3. Run the Server
Using Windows (`ai_venv` with `.env` configured for MySQL or SQLite):
```powershell
.\ai_venv\Scripts\python.exe backend\app.py
```

Or on macOS / Linux using SQLite (no MySQL installation required):
```bash
cd backend
SMARTROAD_DB_URI="sqlite:///smartroad_local.db" FLASK_DEBUG=false python3 app.py
```
Then open:
- **Dashboard:** http://127.0.0.1:5000/dashboard
- **Image Test UI:** http://127.0.0.1:5000/test-image
- **Road Condition Test UI:** http://127.0.0.1:5000/test-road-condition

---

## Hardware Wiring (ESP32 DevKit V1 + Sensors + ESP32-CAM)

| Main ESP32 Pin | Connected Module Pin | Purpose |
| :--- | :--- | :--- |
| `GPIO 21` / `GPIO 22` | MPU6050 `SDA` / `SCL` | I2C accelerometer telemetry |
| `GPIO 16` / `GPIO 17` | NEO-6M GPS `TX` / `RX` | UART2 GPS coordinates (`9600` baud) |
| `GPIO 25` / `GPIO 26` | ESP32-CAM `U0R` / `U0T` | UART1 trigger & CAM IP exchange |
| `3V3` / `VIN (5V)` / `GND` | Module `VCC` / `5V` / `GND` | Common power & ground |

1. Copy `esp32/config.example.h` to `esp32/config.h` and update your Wi-Fi SSID, password, and backend IP.
2. Flash `CameraWebServer` (exposing `/capture`) onto the **AI-Thinker ESP32-CAM**.
3. Flash `esp32/smartroad_node.ino` onto the **ESP32 DevKit V1**.

---

## Main API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/system-status` | Backend, YOLO model, and alert gateway status |
| `GET`/`POST` | `/api/esp32-cam/config` | View or update `ESP32_CAM_CAPTURE_URL` |
| `POST` | `/api/detection` | Ingest bump/GPS detection from ESP32 |
| `POST` | `/api/sensor-readings` | Ingest raw MPU6050 + GPS telemetry from ESP32 nodes |
| `GET` | `/api/sensor-readings` | Query recent raw MPU6050 + GPS telemetry readings |
| `POST` | `/api/detect-image` | Upload road image for YOLOv12 detection |
| `POST` | `/api/vibration-capture` | Vibration trigger &rarr; fetch ESP32-CAM snapshot &rarr; YOLOv12 |
| `POST` | `/api/telemetry/vibration` | Continuous vibration stream for rough-road detection |
| `POST` | `/api/road-condition/analyze-video` | Analyze 5-second road video clip |
| `GET` | `/api/crowd-confirmation` | List GPS-grouped `PotholeCluster` records |
| `GET` | `/api/sms-alerts` | Alert gateway status and notification history |
| `POST` | `/api/sms-alerts/test` | Send a manual test SMS/Email alert |
| `POST` | `/api/ambulance-routes/optimize` | Score and rank ambulance routes around potholes |
| `GET` | `/api/road-health` | Aggregated road health metrics |

---

## Running Tests

```bash
python3 tests/run_all_tests.py
```
