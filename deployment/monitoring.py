"""Data quality, sensor drift and API performance monitoring."""

import json
import sqlite3

from contextlib import closing

import pandas as pd

from scipy.stats import ks_2samp

from deployment.settings import DATA, MODELS
from deployment.prediction_log import LOG_DB, initialize_log
from src.data import load_cmapss


# Monitoring configuration
REQUEST_WINDOW = 500
MIN_DRIFT_SAMPLES = 50
MIN_DRIFT_ENGINES = 10
DRIFT_THRESHOLD = 0.20


def load_reference_data():
    """Load training sensors with engine and cycle metadata."""

    with open(MODELS / "model_config.json", encoding="utf-8") as file:
        config = json.load(file)

    sensor_columns = config["sensor_columns"]

    training_data = load_cmapss(
        DATA / "raw" / "train_FD001.txt"
    )

    partition = pd.read_csv(
        DATA / "processed" / "train_preprocessed.csv",
        usecols=["unit", "split"],
    )

    training_ids = partition.loc[
        partition["split"] == "train", "unit"
    ].unique()

    # Keep metadata so current readings can be compared across engines
    # operating over a similar cycle range.
    return training_data.loc[
        training_data["unit"].isin(training_ids),
        ["unit", "cycle", *sensor_columns],
    ].reset_index(drop=True)


def load_recent_requests(limit=REQUEST_WINDOW):
    """Retrieve recent prediction requests from the monitoring database."""

    initialize_log()

    with closing(sqlite3.connect(LOG_DB, timeout=10)) as connection:

        records = pd.read_sql_query(
            """
            SELECT *
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            connection,
            params=(limit,)
        )

    return records


def calculate_api_statistics(records):
    """Calculate API reliability and prediction statistics."""

    total = len(records)

    if total == 0:
        return {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "invalid_requests": 0,
            "server_errors": 0,
            "success_rate": None,
            "average_latency_ms": None,
            "p95_latency_ms": None,
            "maintenance_alerts": 0,
            "alert_rate": None,
            "average_probability": None
        }

    successful = records.loc[
        records["status_code"] == 200
    ]

    failed = records.loc[
        records["status_code"] >= 400
    ]

    invalid = records.loc[
        records["status_code"] == 422
    ]

    server_errors = records.loc[
        records["status_code"] >= 500
    ]

    alerts = int(successful["maintenance_alert"].sum())

    return {
        "total_requests": total,
        "successful_requests": len(successful),
        "failed_requests": len(failed),
        "invalid_requests": len(invalid),
        "server_errors": len(server_errors),
        "success_rate": len(successful) / total,
        "average_latency_ms": float(
            records["latency_ms"].mean()
        ),
        "p95_latency_ms": float(
            records["latency_ms"].quantile(0.95)
        ),
        "maintenance_alerts": alerts,
        "alert_rate": (
            alerts / len(successful)
            if not successful.empty else None
        ),
        "average_probability": (
            float(successful["failure_probability"].mean())
            if not successful.empty else None
        )
    }


def extract_sensor_readings(records):
    """Extract unique sensor observations with engine/cycle metadata."""

    successful = records.loc[
        (records["status_code"] == 200)
        & records["sensor_readings"].notna()
        & records["engine_id"].notna()
        & records["current_cycle"].notna()
    ]

    # One sensor observation per engine and operating cycle.
    successful = successful.drop_duplicates(
        subset=["engine_id", "current_cycle"],
        keep="first"
    )

    readings = []

    for _, record in successful.iterrows():
        sensor_values = json.loads(record["sensor_readings"])
        sensor_values["unit"] = int(record["engine_id"])
        sensor_values["cycle"] = int(record["current_cycle"])
        readings.append(sensor_values)

    if not readings:
        return pd.DataFrame(columns=["unit", "cycle"])

    return pd.DataFrame(readings)


def _check_legacy_sensor_drift(reference, current):
    """Keep the simple comparison available for metadata-free unit inputs."""

    results = []

    for sensor in reference.columns:
        training_values = reference[sensor].dropna()
        current_values = (
            current[sensor].dropna()
            if sensor in current.columns
            else pd.Series(dtype=float)
        )

        training_min = float(training_values.min())
        training_max = float(training_values.max())
        sample_count = len(current_values)

        outside_range = (
            (current_values < training_min)
            | (current_values > training_max)
        )

        outside_count = int(outside_range.sum())
        drift_score = None

        if sample_count < MIN_DRIFT_SAMPLES:
            status = "Insufficient data"
        else:
            statistic, _ = ks_2samp(
                training_values,
                current_values
            )
            drift_score = float(statistic)
            status = (
                "Drift detected"
                if drift_score >= DRIFT_THRESHOLD
                else "No drift detected"
            )

        results.append({
            "sensor": sensor,
            "training_min": training_min,
            "training_max": training_max,
            "current_mean": (
                float(current_values.mean())
                if sample_count else None
            ),
            "sample_count": sample_count,
            "engine_count": None,
            "reference_engine_count": None,
            "outside_range_count": outside_count,
            "outside_range_percent": (
                outside_count / sample_count * 100
                if sample_count else None
            ),
            "drift_score": drift_score,
            "status": status
        })

    return pd.DataFrame(results)


def check_sensor_drift(reference, current):
    """Check fleet-level drift using independent engine summaries.

    A single engine's normal degradation trajectory must not be treated as
    fleet-wide input drift. Production monitoring therefore compares each
    engine's median sensor reading over the observed cycle range, and only
    evaluates drift when enough independent engines are represented.
    """

    metadata_columns = {"unit", "cycle"}

    # Preserve compatibility with simple, metadata-free test inputs.
    if not metadata_columns.issubset(reference.columns) or not metadata_columns.issubset(current.columns):
        return _check_legacy_sensor_drift(reference, current)

    sensor_columns = [
        column for column in reference.columns
        if column not in metadata_columns
    ]

    current_cycles = pd.to_numeric(
        current["cycle"], errors="coerce"
    ).dropna()

    if current_cycles.empty:
        reference_window = reference.iloc[0:0]
    else:
        reference_window = reference.loc[
            reference["cycle"].between(
                current_cycles.min(),
                current_cycles.max()
            )
        ]

    results = []

    for sensor in sensor_columns:
        training_values = reference_window[sensor].dropna()
        current_values = (
            current[sensor].dropna()
            if sensor in current.columns
            else pd.Series(dtype=float)
        )

        sample_count = len(current_values)
        engine_count = (
            int(current["unit"].nunique())
            if "unit" in current.columns else 0
        )

        reference_engine_medians = (
            reference_window.groupby("unit")[sensor]
            .median()
            .dropna()
        )

        if sensor in current.columns and "unit" in current.columns:
            current_engine_medians = (
                current.groupby("unit")[sensor]
                .median()
                .dropna()
            )
        else:
            current_engine_medians = pd.Series(dtype=float)

        reference_engine_count = len(reference_engine_medians)

        if training_values.empty:
            training_min = None
            training_max = None
            outside_count = 0
            outside_percent = None
        else:
            training_min = float(training_values.min())
            training_max = float(training_values.max())

            outside_range = (
                (current_values < training_min)
                | (current_values > training_max)
            )

            outside_count = int(outside_range.sum())
            outside_percent = (
                outside_count / sample_count * 100
                if sample_count else None
            )

        drift_score = None

        enough_data = (
            sample_count >= MIN_DRIFT_SAMPLES
            and engine_count >= MIN_DRIFT_ENGINES
            and reference_engine_count >= MIN_DRIFT_ENGINES
        )

        if not enough_data:
            status = "Insufficient data"
        else:
            # Each engine contributes one value, avoiding pseudoreplication
            # from treating many cycles of one engine as independent samples.
            statistic, _ = ks_2samp(
                reference_engine_medians,
                current_engine_medians
            )

            drift_score = float(statistic)
            status = (
                "Drift detected"
                if drift_score >= DRIFT_THRESHOLD
                else "No drift detected"
            )

        results.append({
            "sensor": sensor,
            "training_min": training_min,
            "training_max": training_max,
            "current_mean": (
                float(current_values.mean())
                if sample_count else None
            ),
            "sample_count": sample_count,
            "engine_count": engine_count,
            "reference_engine_count": reference_engine_count,
            "outside_range_count": outside_count,
            "outside_range_percent": outside_percent,
            "drift_score": drift_score,
            "status": status
        })

    return pd.DataFrame(results)


def generate_monitoring_report(reference):
    """Generate the complete system monitoring report."""

    records = load_recent_requests()
    statistics = calculate_api_statistics(records)
    current_readings = extract_sensor_readings(records)

    drift_results = check_sensor_drift(
        reference,
        current_readings
    )

    return statistics, drift_results, records
