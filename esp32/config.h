// SmartRoad-AI Hardware Configuration
#ifndef SMARTROAD_CONFIG_H
#define SMARTROAD_CONFIG_H

#define WIFI_SSID               "Brundha"
#define WIFI_PASSWORD           "123456778"

// IP of your Mac running SmartRoad-AI/backend/app.py (check terminal output when starting app.py)
#define BACKEND_HOST            "10.60.219.18"
#define BACKEND_PORT            5000

#define VEHICLE_ID              "ESP32-01"
#define VIBRATION_THRESHOLD_G   1.80
#define TELEMETRY_INTERVAL_MS   1000
#define CAPTURE_COOLDOWN_MS     5000

// Hardware pins
#define MPU6050_ADDR            0x68
#define SDA_PIN                 21
#define SCL_PIN                 22
#define GPS_RX_PIN              16
#define GPS_TX_PIN              17
#define CAM_TX_PIN              25  // -> ESP32-CAM U0R
#define CAM_RX_PIN              26  // <- ESP32-CAM U0T

#endif
