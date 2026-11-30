-- SmartRoad-AI Phase 2 Migration (MySQL 8.0 compatible, non-destructive)
-- Preserves all existing rows in `detection` and adds Phase 2 image detection support.

USE smartroad;

DROP PROCEDURE IF EXISTS smartroad_phase2_migrate;
DELIMITER $$
CREATE PROCEDURE smartroad_phase2_migrate()
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'detection' AND COLUMN_NAME = 'detection_method'
    ) THEN
        ALTER TABLE detection ADD COLUMN detection_method VARCHAR(20) DEFAULT 'VIBRATION';
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'detection' AND COLUMN_NAME = 'image_path'
    ) THEN
        ALTER TABLE detection ADD COLUMN image_path VARCHAR(255) NULL;
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'detection' AND COLUMN_NAME = 'annotated_image_path'
    ) THEN
        ALTER TABLE detection ADD COLUMN annotated_image_path VARCHAR(255) NULL;
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'detection' AND COLUMN_NAME = 'bbox_json'
    ) THEN
        ALTER TABLE detection ADD COLUMN bbox_json TEXT NULL;
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'detection' AND COLUMN_NAME = 'status_label'
    ) THEN
        ALTER TABLE detection ADD COLUMN status_label VARCHAR(60) NULL;
    END IF;
END$$
DELIMITER ;

CALL smartroad_phase2_migrate();
DROP PROCEDURE IF EXISTS smartroad_phase2_migrate;

UPDATE detection
SET detection_method = 'VIBRATION'
WHERE detection_method IS NULL;

CREATE TABLE IF NOT EXISTS image_analyses (
    id INT NOT NULL AUTO_INCREMENT,
    vehicle_id VARCHAR(50) NOT NULL DEFAULT 'SIM_UPLOAD',
    source_mode VARCHAR(20) NOT NULL DEFAULT 'upload',
    latitude FLOAT NULL,
    longitude FLOAT NULL,
    pothole_detected TINYINT(1) NOT NULL DEFAULT 0,
    pothole_count INT NOT NULL DEFAULT 0,
    max_confidence FLOAT NULL,
    severity VARCHAR(20) NULL,
    status_label VARCHAR(60) NOT NULL,
    original_image_path VARCHAR(255) NOT NULL,
    annotated_image_path VARCHAR(255) NOT NULL,
    detections_json TEXT NULL,
    linked_detection_id INT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    KEY idx_image_analyses_created_at (created_at),
    KEY idx_image_analyses_linked_detection (linked_detection_id),
    CONSTRAINT fk_image_analyses_detection
        FOREIGN KEY (linked_detection_id) REFERENCES detection(id)
        ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
