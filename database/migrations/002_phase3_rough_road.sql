-- SmartRoad-AI Phase 3 Migration (MySQL 8.0 compatible, non-destructive)
-- Adds vehicle_states and road_condition_events tables for continuous vibration & video analysis.

USE smartroad;

CREATE TABLE IF NOT EXISTS vehicle_states (
    vehicle_id VARCHAR(50) NOT NULL,
    current_state VARCHAR(30) NOT NULL DEFAULT 'NORMAL',
    last_condition VARCHAR(80) NOT NULL DEFAULT 'Normal road',
    last_acceleration FLOAT DEFAULT 0,
    last_latitude FLOAT NULL,
    last_longitude FLOAT NULL,
    last_video_triggered_at DATETIME NULL,
    normal_since DATETIME NULL,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (vehicle_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE IF NOT EXISTS road_condition_events (
    id INT NOT NULL AUTO_INCREMENT,
    vehicle_id VARCHAR(50) NOT NULL,
    state VARCHAR(30) NOT NULL DEFAULT 'ROUGH_ROAD_ANALYSIS',
    road_condition VARCHAR(80) NOT NULL,
    alert_message VARCHAR(255) NULL,
    latitude FLOAT NULL,
    longitude FLOAT NULL,
    avg_acceleration FLOAT NULL,
    max_acceleration FLOAT NULL,
    vibration_duration_sec FLOAT NULL,
    video_path VARCHAR(255) NULL,
    preview_image_path VARCHAR(255) NULL,
    video_duration_sec FLOAT NULL,
    frames_analyzed INT DEFAULT 0,
    potholes_in_video INT DEFAULT 0,
    cracks_in_video INT DEFAULT 0,
    camera_available TINYINT(1) NOT NULL DEFAULT 1,
    analysis_summary_json TEXT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    KEY idx_road_condition_vehicle (vehicle_id),
    KEY idx_road_condition_created (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
