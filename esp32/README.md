# SmartRoad-AI Hardware Integration Guide

The backend operates in two modular modes without requiring code changes:

1. **Simulation Mode (Default):**
   - Leave `ESP32_CAM_CAPTURE_URL` blank in `.env`.
   - Use the **Dashboard** (`http://127.0.0.1:5000/dashboard`) to upload images, upload 5-second road videos, simulate MPU6050 vibration states, test crowd confirmation, preview Demo Mode SMS alerts, and optimize ambulance routes.

2. **Hardware Mode (ESP32 DevKit V1 + MPU6050 + NEO-6M GPS + ESP32-CAM):**
   - Flash the ESP32-CAM with standard `CameraWebServer` (exposing `http://<esp32-cam-ip>/capture`).
   - Set `ESP32_CAM_CAPTURE_URL=http://<esp32-cam-ip>/capture` in `.env`.
   - Copy `esp32/config.example.h` to `esp32/config.h` with your Wi-Fi and Flask server IP, and deploy `esp32/smartroad_node.ino` on the ESP32 DevKit V1.
   - When the MPU6050 detects a spike (`>= VIBRATION_THRESHOLD_G`), `POST /api/vibration-capture` automatically pulls a snapshot from `ESP32_CAM_CAPTURE_URL`, runs YOLOv12, and proceeds only if a pothole (`D40`) is confirmed.
   - If vibration stays high continuously, `POST /api/telemetry/vibration` switches the vehicle to `ROUGH_ROAD_ANALYSIS` and records a 5-second clip from `ESP32_CAM_CAPTURE_URL`.
