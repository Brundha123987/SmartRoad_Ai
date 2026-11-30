"""Non-destructive database schema sync for SmartRoad-AI."""

import logging
from sqlalchemy import inspect, text
from extensions import db

logger = logging.getLogger(__name__)

PHASE2_DETECTION_COLUMNS = {
    "detection_method": "VARCHAR(20) DEFAULT 'VIBRATION'",
    "image_path": "VARCHAR(255) NULL",
    "annotated_image_path": "VARCHAR(255) NULL",
    "bbox_json": "TEXT NULL",
    "status_label": "VARCHAR(60) NULL",
    "cluster_id": "INT NULL",
}


def ensure_schema() -> None:
    """Safely add missing schema columns and tables without losing existing data."""
    # Ensure new tables (like pothole_clusters) exist before adding foreign-key columns.
    db.create_all()

    inspector = inspect(db.engine)
    existing_tables = set(inspector.get_table_names())

    if "detection" in existing_tables:
        existing_cols = {col["name"] for col in inspector.get_columns("detection")}
        for col_name, col_ddl in PHASE2_DETECTION_COLUMNS.items():
            if col_name not in existing_cols:
                logger.info("Adding missing column detection.%s", col_name)
                db.session.execute(
                    text(f"ALTER TABLE detection ADD COLUMN {col_name} {col_ddl}")
                )
        db.session.execute(
            text(
                "UPDATE detection SET detection_method = 'VIBRATION' "
                "WHERE detection_method IS NULL"
            )
        )
        db.session.commit()
