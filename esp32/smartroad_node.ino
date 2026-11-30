/*
 * SmartRoad-AI ESP32 DevKit V1 Telemetry & Capture Node
 * (MPU6050 + NEO-6M GPS + ESP32-CAM UART Link)
 *
 * - Streams vibration telemetry to POST /api/telemetry/vibration
 * - Triggers POST /api/vibration-capture when acceleration >= VIBRATION_THRESHOLD_G
 * - Notifies ESP32-CAM over Serial1 to flash LED on bump and prints CAM IP
 */

#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <TinyGPSPlus.h>
#include <math.h>
#include "config.h"

TinyGPSPlus gps;
unsigned long lastTelemetryMs = 0;
unsigned long lastCaptureMs = 0;
String camIP = "";

void writeMPURegister(byte reg, byte value) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

int16_t readMPUWord(byte reg) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(reg);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU6050_ADDR, 2);
  if (Wire.available() < 2) return 0;
  return (Wire.read() << 8) | Wire.read();
}

float readMpu6050TotalG() {
  float ax = readMPUWord(0x3B) / 16384.0;
  float ay = readMPUWord(0x3D) / 16384.0;
  float az = readMPUWord(0x3F) / 16384.0;
  return sqrt(ax * ax + ay * ay + az * az);
}

void readNeo6mGps(float &lat, float &lng) {
  if (gps.location.isValid()) {
    lat = (float)gps.location.lat();
    lng = (float)gps.location.lng();
  } else {
    // Fallback coordinates when indoors without GPS fix
    lat = 12.9716;
    lng = 77.5946;
  }
}

void readCameraMessages() {
  while (Serial1.available()) {
    String msg = Serial1.readStringUntil('\n');
    msg.trim();
    if (msg.startsWith("CAM_IP:")) {
      String ip = msg.substring(7);
      if (ip != camIP) {
        camIP = ip;
        Serial.println("==========================================");
        Serial.println(" ESP32-CAM CAPTURE: http://" + camIP + "/capture");
        Serial.println(" ESP32-CAM STREAM : http://" + camIP + "/stream");
        Serial.println("==========================================");
      }
    }
  }
}

int postJson(const String &path, const String &payload) {
  if (WiFi.status() != WL_CONNECTED) return -1;
  HTTPClient http;
  String url = String("http://") + BACKEND_HOST + ":" + String(BACKEND_PORT) + path;
  http.begin(url);
  http.addHeader("Content-Type", "application/json");
  int code = http.POST(payload);
  http.end();
  return code;
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial1.begin(115200, SERIAL_8N1, CAM_RX_PIN, CAM_TX_PIN);
  Serial1.setTimeout(50);

  Wire.begin(SDA_PIN, SCL_PIN);
  writeMPURegister(0x6B, 0x00);  // Wake up MPU6050

  Serial2.begin(9600, SERIAL_8N1, GPS_RX_PIN, GPS_TX_PIN);

  Serial.print("Connecting to Wi-Fi: ");
  Serial.println(WIFI_SSID);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\n[OK] Wi-Fi connected! ESP32 IP: " + WiFi.localIP().toString());
}

void loop() {
  while (Serial2.available()) {
    gps.encode(Serial2.read());
  }
  readCameraMessages();

  unsigned long now = millis();
  float accelG = readMpu6050TotalG();
  float lat = 0.0, lng = 0.0;
  readNeo6mGps(lat, lng);

  String payload = String("{\"vehicle_id\":\"") + VEHICLE_ID +
                   "\",\"acceleration\":" + String(accelG, 2) +
                   ",\"latitude\":" + String(lat, 6) +
                   ",\"longitude\":" + String(lng, 6) + "}";

  // 1. Trigger ESP32-CAM capture + YOLOv12 verification on impact spike
  if (accelG >= VIBRATION_THRESHOLD_G && (now - lastCaptureMs >= CAPTURE_COOLDOWN_MS)) {
    lastCaptureMs = now;
    Serial1.println("BUMP");  // Flash CAM LED
    int code = postJson("/api/vibration-capture", payload);
    Serial.printf("[BUMP] %.2fg -> /api/vibration-capture HTTP %d\n", accelG, code);
  }

  // 2. Periodic telemetry stream for continuous rough-road analysis
  if (now - lastTelemetryMs >= TELEMETRY_INTERVAL_MS) {
    lastTelemetryMs = now;
    postJson("/api/telemetry/vibration", payload);
  }

  delay(50);
}
