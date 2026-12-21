/*
 * SmartRoad-AI ESP32 Bluetooth Car + MPU6050 + GPS Backend Telemetry Node
 *
 * Preserves Dabble Bluetooth GamePad motor control (L298N on pins 26, 25, 33, 32),
 * MPU6050 (I2C SDA 21, SCL 22), and NEO-6M GPS (Serial2 RX 16, TX 17),
 * prints instant "POTHOLE DETECTED!" alerts in Serial Monitor on vibration spikes,
 * and streams all readings to Flask POST /api/sensor-readings (MySQL).
 */

#define CUSTOM_SETTINGS
#define INCLUDE_GAMEPAD_MODULE

#include <DabbleESP32.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <TinyGPSPlus.h>
#include <math.h>

// =====================================
// WI-FI & BACKEND SERVER CONFIGURATION
// =====================================

const char* WIFI_SSID     = "Brundha";
const char* WIFI_PASSWORD = "123456778";

// IP address of the PC running SmartRoad_Ai/backend/app.py
const char* BACKEND_HOST  = "10.22.134.216";
const int   BACKEND_PORT  = 5000;
const char* VEHICLE_ID    = "ESP32-01";

// Pothole vibration trigger threshold in g (matches backend VIBRATION_TRIGGER_THRESHOLD=1.5)
const float POTHOLE_THRESHOLD_G = 1.50;

// Indoor testing helper: when GPS has no satellite fix indoors, send fallback coords
// (gps_valid is still logged accurately as false in MySQL)
const bool  USE_INDOOR_FALLBACK_GPS = true;
const float FALLBACK_LAT = 12.9716;
const float FALLBACK_LNG = 77.5946;

// =====================================
// MOTOR DRIVER CONNECTIONS - L298N
// =====================================

const int in1 = 26;
const int in2 = 25;
const int in3 = 33;
const int in4 = 32;

// =====================================
// MPU6050 CONNECTIONS
// =====================================

byte mpuAddr = 0x68;  // Auto-detects 0x68 or 0x69

const int SDA_PIN = 21;
const int SCL_PIN = 22;

int16_t accX, accY, accZ;
int16_t gyroX, gyroY, gyroZ;
int16_t tempRaw;

float accelX = 0.0, accelY = 0.0, accelZ = 0.0, totalAccel = 0.0;
float peakAccelInWindow = 0.0;
float gyroX_dps = 0.0, gyroY_dps = 0.0, gyroZ_dps = 0.0;
float temperature = 0.0;

// =====================================
// GPS CONNECTIONS
// =====================================

TinyGPSPlus gps;
HardwareSerial GPS_Serial(2);

const int GPS_RX = 16;
const int GPS_TX = 17;

// =====================================
// TIMING
// =====================================

unsigned long previousMillis = 0;
const unsigned long interval = 1000;

unsigned long lastSampleMs = 0;
const unsigned long sampleInterval = 50;  // Fast 20Hz vibration check so spikes aren't missed

unsigned long lastPotholeAlertMs = 0;
const unsigned long potholeAlertCooldownMs = 3000;

unsigned long lastWifiRetryMs = 0;
const unsigned long wifiRetryInterval = 15000;

// =====================================
// MOTOR CONTROL FUNCTIONS
// =====================================

void stopMotors() {
  digitalWrite(in1, LOW);
  digitalWrite(in2, LOW);
  digitalWrite(in3, LOW);
  digitalWrite(in4, LOW);
}

void forward() {
  digitalWrite(in1, LOW);
  digitalWrite(in2, HIGH);
  digitalWrite(in3, HIGH);
  digitalWrite(in4, LOW);
}

void backward() {
  digitalWrite(in1, HIGH);
  digitalWrite(in2, LOW);
  digitalWrite(in3, LOW);
  digitalWrite(in4, HIGH);
}

void left() {
  digitalWrite(in1, HIGH);
  digitalWrite(in2, LOW);
  digitalWrite(in3, HIGH);
  digitalWrite(in4, LOW);
}

void right() {
  digitalWrite(in1, LOW);
  digitalWrite(in2, HIGH);
  digitalWrite(in3, LOW);
  digitalWrite(in4, HIGH);
}

// =====================================
// HELPER: SEVERITY LABEL
// =====================================

const char* getSeverityLabel(float gForce) {
  if (gForce >= 2.50) return "HIGH";
  if (gForce >= 1.80) return "MEDIUM";
  return "LOW";
}

// =====================================
// MPU6050 INITIALIZATION
// =====================================

bool mpuConnected = false;
unsigned long lastMpuRetryMs = 0;

bool tryWakeMPU(byte addr) {
  Wire.beginTransmission(addr);
  Wire.write(0x6B);
  Wire.write(0x00);
  return Wire.endTransmission() == 0;
}

void scanI2CBus() {
  byte found = 0;
  Serial.print("I2C scan (SDA=21, SCL=22): ");
  for (byte addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      Serial.print("0x");
      if (addr < 16) Serial.print("0");
      Serial.print(addr, HEX);
      Serial.print(" ");
      found++;
    }
  }
  if (found == 0) {
    Serial.println("NO I2C devices found! Check VCC(3V3/VIN), GND, SDA(21), SCL(22).");
  } else {
    Serial.println();
  }
}

void initializeMPU6050() {
  if (tryWakeMPU(0x68)) {
    mpuAddr = 0x68;
    mpuConnected = true;
    Serial.println("MPU6050 connected successfully at 0x68!");
    return;
  }
  if (tryWakeMPU(0x69)) {
    mpuAddr = 0x69;
    mpuConnected = true;
    Serial.println("MPU6050 connected successfully at 0x69!");
    return;
  }

  mpuConnected = false;
  Serial.println("MPU6050 connection failed (tried 0x68 and 0x69)!");
  scanI2CBus();
}

// =====================================
// READ MPU6050 DATA
// =====================================

void readMPU6050() {
  if (!mpuConnected) {
    return;
  }

  Wire.beginTransmission(mpuAddr);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) {
    mpuConnected = false;
    return;
  }

  byte received = Wire.requestFrom((uint8_t)mpuAddr, (uint8_t)14, (uint8_t)true);

  if (received == 14) {
    accX = (int16_t)((Wire.read() << 8) | Wire.read());
    accY = (int16_t)((Wire.read() << 8) | Wire.read());
    accZ = (int16_t)((Wire.read() << 8) | Wire.read());

    tempRaw = (int16_t)((Wire.read() << 8) | Wire.read());

    gyroX = (int16_t)((Wire.read() << 8) | Wire.read());
    gyroY = (int16_t)((Wire.read() << 8) | Wire.read());
    gyroZ = (int16_t)((Wire.read() << 8) | Wire.read());

    // Convert acceleration into g
    accelX = accX / 16384.0;
    accelY = accY / 16384.0;
    accelZ = accZ / 16384.0;
    totalAccel = sqrt(accelX * accelX + accelY * accelY + accelZ * accelZ);

    if (totalAccel > peakAccelInWindow) {
      peakAccelInWindow = totalAccel;
    }

    // Convert gyroscope into degrees/second
    gyroX_dps = gyroX / 131.0;
    gyroY_dps = gyroY / 131.0;
    gyroZ_dps = gyroZ / 131.0;

    // Calculate temperature
    temperature = (tempRaw / 340.0) + 36.53;
  }
}

// =====================================
// DISPLAY MPU6050 DATA
// =====================================

void displayMPUData(float reportAccel) {
  Serial.println("\n========== MPU6050 ==========");

  if (!mpuConnected) {
    Serial.println("MPU6050 unavailable!");
    return;
  }

  Serial.print("Acceleration X: ");
  Serial.print(accelX);
  Serial.println(" g");

  Serial.print("Acceleration Y: ");
  Serial.print(accelY);
  Serial.println(" g");

  Serial.print("Acceleration Z: ");
  Serial.print(accelZ);
  Serial.println(" g");

  Serial.print("Total Accel (Peak): ");
  Serial.print(reportAccel);
  Serial.println(" g");

  if (reportAccel >= POTHOLE_THRESHOLD_G) {
    Serial.print("Status: POTHOLE DETECTED! (Severity: ");
    Serial.print(getSeverityLabel(reportAccel));
    Serial.println(")");
  } else {
    Serial.println("Status: Normal Road");
  }

  Serial.print("Gyroscope X: ");
  Serial.print(gyroX_dps);
  Serial.println(" deg/s");

  Serial.print("Gyroscope Y: ");
  Serial.print(gyroY_dps);
  Serial.println(" deg/s");

  Serial.print("Gyroscope Z: ");
  Serial.print(gyroZ_dps);
  Serial.println(" deg/s");

  Serial.print("Temperature: ");
  Serial.print(temperature);
  Serial.println(" C");
}

// =====================================
// DISPLAY GPS DATA
// =====================================

void displayGPSData() {
  Serial.println("\n========== GPS ==========");

  if (gps.location.isValid()) {
    Serial.print("Latitude: ");
    Serial.println(gps.location.lat(), 6);

    Serial.print("Longitude: ");
    Serial.println(gps.location.lng(), 6);
  } else {
    Serial.println("GPS location not fixed yet.");
  }

  if (gps.satellites.isValid()) {
    Serial.print("Satellites: ");
    Serial.println(gps.satellites.value());
  } else {
    Serial.println("Satellites: Waiting...");
  }

  if (gps.speed.isValid()) {
    Serial.print("Speed: ");
    Serial.print(gps.speed.kmph());
    Serial.println(" km/h");
  } else {
    Serial.println("Speed: Waiting...");
  }
}

// =====================================
// SEND READINGS TO FLASK BACKEND
// =====================================

void sendReadingsToBackend(float accelToSend) {
  if (WiFi.status() != WL_CONNECTED) {
    unsigned long now = millis();
    if (now - lastWifiRetryMs >= wifiRetryInterval) {
      lastWifiRetryMs = now;
      Serial.println("[Wi-Fi] Reconnecting...");
      WiFi.reconnect();
    }
    return;
  }

  bool gpsValid = gps.location.isValid();
  String latStr = "null";
  String lngStr = "null";

  if (gpsValid) {
    latStr = String(gps.location.lat(), 6);
    lngStr = String(gps.location.lng(), 6);
  } else if (USE_INDOOR_FALLBACK_GPS) {
    latStr = String(FALLBACK_LAT, 6);
    lngStr = String(FALLBACK_LNG, 6);
  }

  String satStr = gps.satellites.isValid() ? String(gps.satellites.value()) : "null";
  String spdStr = gps.speed.isValid() ? String(gps.speed.kmph(), 2) : "null";

  String payload = "{";
  payload += "\"vehicle_id\":\"" + String(VEHICLE_ID) + "\",";
  payload += "\"mpu_connected\":" + String(mpuConnected ? "true" : "false") + ",";
  payload += "\"accel_x\":" + String(accelX, 4) + ",";
  payload += "\"accel_y\":" + String(accelY, 4) + ",";
  payload += "\"accel_z\":" + String(accelZ, 4) + ",";
  payload += "\"total_accel\":" + String(accelToSend, 4) + ",";
  payload += "\"gyro_x\":" + String(gyroX_dps, 2) + ",";
  payload += "\"gyro_y\":" + String(gyroY_dps, 2) + ",";
  payload += "\"gyro_z\":" + String(gyroZ_dps, 2) + ",";
  payload += "\"temperature\":" + (mpuConnected ? String(temperature, 2) : String("null")) + ",";
  payload += "\"gps_valid\":" + String(gpsValid ? "true" : "false") + ",";
  payload += "\"latitude\":" + latStr + ",";
  payload += "\"longitude\":" + lngStr + ",";
  payload += "\"satellites\":" + satStr + ",";
  payload += "\"speed_kmph\":" + spdStr;
  payload += "}";

  HTTPClient http;
  String url = String("http://") + BACKEND_HOST + ":" + String(BACKEND_PORT) + "/api/sensor-readings";
  http.begin(url);
  http.setTimeout(1500);
  http.addHeader("Content-Type", "application/json");

  int httpCode = http.POST(payload);
  Serial.print("[Backend] POST /api/sensor-readings -> HTTP ");
  Serial.println(httpCode);
  http.end();
}

// =====================================
// SETUP
// =====================================

void setup() {
  Serial.begin(115200);

  // Initialize motor pins
  pinMode(in1, OUTPUT);
  pinMode(in2, OUTPUT);
  pinMode(in3, OUTPUT);
  pinMode(in4, OUTPUT);

  stopMotors();

  // Start Dabble Bluetooth
  Dabble.begin("ESP32_CAR_BT");
  Serial.println("Dabble Bluetooth Started!");

  // Connect Wi-Fi (non-fatal timeout so Bluetooth car control still works if Wi-Fi is down)
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to Wi-Fi");
  unsigned long wifiStart = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - wifiStart < 10000) {
    delay(250);
    Serial.print(".");
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\nWi-Fi connected! IP: " + WiFi.localIP().toString());
  } else {
    Serial.println("\nWi-Fi not connected yet (will retry in background).");
  }

  // Initialize MPU6050
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);
  delay(150);
  initializeMPU6050();

  // Initialize GPS
  GPS_Serial.begin(9600, SERIAL_8N1, GPS_RX, GPS_TX);
  Serial.println("GPS Serial Started!");

  Serial.println("\nSmartRoad-AI System Started!");
  Serial.println("--------------------------------");
}

// =====================================
// MAIN LOOP
// =====================================

void loop() {
  // Process Dabble app input
  Dabble.processInput();

  // Read GPS continuously
  while (GPS_Serial.available()) {
    gps.encode(GPS_Serial.read());
  }

  // MOTOR CONTROL USING DABBLE GAMEPAD
  if (GamePad.isUpPressed()) {
    forward();
  } else if (GamePad.isDownPressed()) {
    backward();
  } else if (GamePad.isLeftPressed()) {
    left();
  } else if (GamePad.isRightPressed()) {
    right();
  } else {
    stopMotors();
  }

  unsigned long now = millis();

  // Fast 20Hz vibration check so sudden bumps immediately print "POTHOLE DETECTED!"
  if (mpuConnected && (now - lastSampleMs >= sampleInterval)) {
    lastSampleMs = now;
    readMPU6050();

    if (totalAccel >= POTHOLE_THRESHOLD_G && (now - lastPotholeAlertMs >= potholeAlertCooldownMs)) {
      lastPotholeAlertMs = now;
      Serial.println("\n>>> [ALERT] POTHOLE DETECTED! Vibration: " + String(totalAccel, 2) +
                     " g (Severity: " + String(getSeverityLabel(totalAccel)) + ") <<<");
      sendReadingsToBackend(totalAccel);
    }
  }

  // Display full sensor summary & send periodic reading every second
  if (now - previousMillis >= interval) {
    previousMillis = now;

    if (!mpuConnected && (now - lastMpuRetryMs >= 3000)) {
      lastMpuRetryMs = now;
      initializeMPU6050();
    }

    readMPU6050();
    float reportAccel = (peakAccelInWindow > totalAccel) ? peakAccelInWindow : totalAccel;

    displayMPUData(reportAccel);
    displayGPSData();
    sendReadingsToBackend(reportAccel);

    peakAccelInWindow = 0.0;
    Serial.println("--------------------------------");
  }
}
