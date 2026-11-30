-- SmartRoad-AI Phase 5 Migration (MySQL 8.0 compatible, non-destructive)
-- Creates sms_notifications table for crowd-confirmed pothole alerts.

USE smartroad;

CREATE TABLE IF NOT EXISTS sms_notifications (
    id INT NOT NULL AUTO_INCREMENT,
    cluster_id INT NULL,
    recipient VARCHAR(40) NOT NULL,
    message_body TEXT NOT NULL,
    severity VARCHAR(20) NOT NULL,
    confirmation_count INT NOT NULL DEFAULT 0,
    latitude FLOAT NULL,
    longitude FLOAT NULL,
    status VARCHAR(30) NOT NULL,
    demo_mode TINYINT(1) NOT NULL DEFAULT 1,
    provider VARCHAR(40) NOT NULL DEFAULT 'twilio_demo',
    provider_message_sid VARCHAR(80) NULL,
    error_message TEXT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    KEY idx_sms_cluster_id (cluster_id),
    KEY idx_sms_created_at (created_at),
    CONSTRAINT fk_sms_cluster
        FOREIGN KEY (cluster_id) REFERENCES pothole_clusters(id)
        ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
