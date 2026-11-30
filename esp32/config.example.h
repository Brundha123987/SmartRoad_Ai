// SmartRoad-AI Hardware Configuration (separate from sketch logic)
// Copy this file to config.h and fill in your Wi-Fi, Flask server IP, and ESP32-CAM URL.

#ifndef SMARTROAD_CONFIG_H
#define SMARTROAD_CONFIG_H

#define WIFI_SSID               "YOUR_WIFI_SSID"
#define WIFI_PASSWORD           "YOUR_WIFI_PASSWORD"

#define BACKEND_HOST            "192.168.1.100"
#define BACKEND_PORT            5000

#define VEHICLE_ID              "ESP32-01"
#define VIBRATION_THRESHOLD_G   1.50
#define TELEMETRY_INTERVAL_MS   1000

#endif
