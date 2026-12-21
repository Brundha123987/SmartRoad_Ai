-- SmartRoad-AI Sensor Telemetry Migration (MySQL 8.0 compatible, non-destructive)
-- Creates sensor_readings table for raw MPU6050 + GPS telemetry from ESP32 nodes.

USE smartroad;

CREATE TABLE IF NOT EXISTS sensor_readings (
    id INT NOT NULL AUTO_INCREMENT,
    vehicle_id VARCHAR(50) NOT NULL DEFAULT 'ESP32-01',
    mpu_connected TINYINT(1) NOT NULL DEFAULT 1,
    accel_x FLOAT NOT NULL DEFAULT 0,
    accel_y FLOAT NOT NULL DEFAULT 0,
    accel_z FLOAT NOT NULL DEFAULT 0,
    total_accel FLOAT NOT NULL DEFAULT 0,
    gyro_x FLOAT NOT NULL DEFAULT 0,
    gyro_y FLOAT NOT NULL DEFAULT 0,
    gyro_z FLOAT NOT NULL DEFAULT 0,
    temperature FLOAT NULL,
    gps_valid TINYINT(1) NOT NULL DEFAULT 0,
    latitude FLOAT NULL,
    longitude FLOAT NULL,
    satellites INT NULL,
    speed_kmph FLOAT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    KEY idx_sensor_readings_vehicle (vehicle_id),
    KEY idx_sensor_readings_created (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
