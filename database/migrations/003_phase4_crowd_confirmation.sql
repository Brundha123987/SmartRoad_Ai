-- SmartRoad-AI Phase 4 Migration (MySQL 8.0 compatible, non-destructive)
-- Creates pothole_clusters table and links detection.cluster_id.

USE smartroad;

CREATE TABLE IF NOT EXISTS pothole_clusters (
    id INT NOT NULL AUTO_INCREMENT,
    centroid_latitude FLOAT NOT NULL,
    centroid_longitude FLOAT NOT NULL,
    severity VARCHAR(20) NOT NULL DEFAULT 'LOW',
    confirmation_status VARCHAR(30) NOT NULL DEFAULT 'PENDING',
    unique_vehicle_count INT NOT NULL DEFAULT 1,
    total_reports INT NOT NULL DEFAULT 1,
    max_ai_confidence FLOAT NULL,
    avg_ai_confidence FLOAT NULL,
    detection_methods_json TEXT NULL,
    vehicles_json TEXT NULL,
    first_detected_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    last_detected_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    sms_sent TINYINT(1) NOT NULL DEFAULT 0,
    sms_sent_at DATETIME NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    KEY idx_pothole_clusters_coords (centroid_latitude, centroid_longitude),
    KEY idx_pothole_clusters_status (confirmation_status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

DROP PROCEDURE IF EXISTS smartroad_phase4_migrate;
DELIMITER $$
CREATE PROCEDURE smartroad_phase4_migrate()
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'detection' AND COLUMN_NAME = 'cluster_id'
    ) THEN
        ALTER TABLE detection ADD COLUMN cluster_id INT NULL;
        CREATE INDEX idx_detection_cluster_id ON detection (cluster_id);
        ALTER TABLE detection
            ADD CONSTRAINT fk_detection_cluster
            FOREIGN KEY (cluster_id) REFERENCES pothole_clusters(id)
            ON DELETE SET NULL;
    END IF;
END$$
DELIMITER ;

CALL smartroad_phase4_migrate();
DROP PROCEDURE IF EXISTS smartroad_phase4_migrate;
