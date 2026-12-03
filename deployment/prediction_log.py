"""Persistent logging for prediction requests and API performance."""

import json
import sqlite3

from datetime import datetime, timezone

from deployment.settings import RUNTIME


LOG_DB = RUNTIME / "predictions.db"


def initialize_log():
    """Create the prediction log table if it does not exist."""

    with sqlite3.connect(LOG_DB, timeout=10) as connection:

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                engine_id INTEGER,
                current_cycle INTEGER,
                model_name TEXT,
                model_version TEXT,
                failure_probability REAL,
                threshold REAL,
                predicted_class INTEGER,
                maintenance_alert INTEGER,
                estimated_rul REAL,
                latency_ms REAL NOT NULL,
                status_code INTEGER NOT NULL,
                error TEXT,
                sensor_readings TEXT
            )
            """
        )


def log_prediction(
    prediction,
    engine_id,
    current_cycle,
    model_name,
    model_version,
    latency_ms,
    status_code,
    error=None,
    sensor_readings=None
):
    """Record a successful or unsuccessful prediction request."""

    prediction = prediction or {}

    timestamp = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(LOG_DB, timeout=10) as connection:

        connection.execute(
            """
            INSERT INTO prediction_logs (
                timestamp,
                engine_id,
                current_cycle,
                model_name,
                model_version,
                failure_probability,
                threshold,
                predicted_class,
                maintenance_alert,
                estimated_rul,
                latency_ms,
                status_code,
                error,
                sensor_readings
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                engine_id,
                current_cycle,
                model_name,
                model_version,
                prediction.get("failure_probability"),
                prediction.get("threshold"),
                prediction.get("predicted_class"),
                prediction.get("maintenance_alert"),
                prediction.get("estimated_rul"),
                round(latency_ms, 2),
                status_code,
                error,
                json.dumps(sensor_readings)
                if sensor_readings is not None else None
            )
        )