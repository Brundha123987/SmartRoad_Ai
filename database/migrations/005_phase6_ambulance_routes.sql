-- SmartRoad-AI Phase 6 Migration (MySQL 8.0 compatible, non-destructive)
-- Creates ambulance_route_logs table for route optimization history.

USE smartroad;

CREATE TABLE IF NOT EXISTS ambulance_route_logs (
    id INT NOT NULL AUTO_INCREMENT,
    origin_label VARCHAR(120) NOT NULL,
    destination_label VARCHAR(120) NOT NULL,
    origin_latitude FLOAT NOT NULL,
    origin_longitude FLOAT NOT NULL,
    destination_latitude FLOAT NOT NULL,
    destination_longitude FLOAT NOT NULL,
    routing_mode VARCHAR(30) NOT NULL DEFAULT 'demo',
    recommended_route_name VARCHAR(120) NOT NULL,
    recommended_travel_min FLOAT NOT NULL,
    recommended_risk_penalty FLOAT NOT NULL,
    recommended_cost FLOAT NOT NULL,
    explanation TEXT NULL,
    comparison_json TEXT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    KEY idx_ambulance_routes_created (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
