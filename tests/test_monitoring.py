"""Tests for API statistics and sensor monitoring."""

import pandas as pd
import pytest

from deployment.monitoring import (
    calculate_api_statistics,
    check_sensor_drift,
    extract_sensor_readings,
)


def test_empty_request_statistics():
    """Handle a monitoring database without recorded requests."""

    statistics = calculate_api_statistics(pd.DataFrame())

    assert statistics["total_requests"] == 0
    assert statistics["success_rate"] is None


def test_api_statistics():
    """Calculate request outcomes and latency correctly."""

    records = pd.DataFrame({
        "status_code": [200, 200, 422, 500],
        "latency_ms": [100, 200, 50, 50],
        "maintenance_alert": [True, False, None, None],
        "failure_probability": [0.8, 0.1, None, None]
    })

    statistics = calculate_api_statistics(records)

    assert statistics["total_requests"] == 4
    assert statistics["successful_requests"] == 2
    assert statistics["failed_requests"] == 2
    assert statistics["invalid_requests"] == 1
    assert statistics["server_errors"] == 1
    assert statistics["success_rate"] == 0.5
    assert statistics["average_latency_ms"] == 100
    assert statistics["maintenance_alerts"] == 1
    assert statistics["alert_rate"] == 0.5
    assert statistics["average_probability"] == pytest.approx(0.45)


def test_matching_distributions():
    """Identical metadata-free distributions should not trigger drift."""

    reference = pd.DataFrame({"sensor_2": range(100)})
    current = reference.copy()

    result = check_sensor_drift(reference, current)

    assert result.iloc[0]["drift_score"] == 0
    assert result.iloc[0]["status"] == "No drift detected"
    assert result.iloc[0]["outside_range_count"] == 0


def test_shifted_distributions():
    """A substantial metadata-free distribution shift should trigger drift."""

    reference = pd.DataFrame({"sensor_2": range(100)})
    current = pd.DataFrame({"sensor_2": range(200, 300)})

    result = check_sensor_drift(reference, current)

    assert result.iloc[0]["drift_score"] == 1
    assert result.iloc[0]["status"] == "Drift detected"
    assert result.iloc[0]["outside_range_count"] == 100


def test_insufficient_observations():
    """Avoid evaluating drift when the sample is too small."""

    reference = pd.DataFrame({"sensor_2": range(100)})
    current = pd.DataFrame({"sensor_2": [20, 21, 22]})

    result = check_sensor_drift(reference, current)

    assert result.iloc[0]["status"] == "Insufficient data"
    assert pd.isna(result.iloc[0]["drift_score"])


def test_duplicate_sensor_observations():
    """Avoid counting repeated engine cycles multiple times."""

    records = pd.DataFrame({
        "status_code": [200, 200, 200, 422],
        "engine_id": [1, 1, 1, 1],
        "current_cycle": [2, 2, 1, 3],
        "sensor_readings": [
            '{"sensor_2": 642.5}',
            '{"sensor_2": 642.5}',
            '{"sensor_2": 641.8}',
            None
        ]
    })

    readings = extract_sensor_readings(records)

    assert len(readings) == 2
    assert set(readings["unit"]) == {1}
    assert set(readings["cycle"]) == {1, 2}


def test_training_reference():
    """Verify that drift monitoring excludes validation engines."""

    from deployment.monitoring import load_reference_data

    reference = load_reference_data()

    assert len(reference) == 16561
    assert {"unit", "cycle"}.issubset(reference.columns)


def test_single_engine_replay_does_not_raise_fleet_drift():
    """One engine's normal trajectory is insufficient for fleet drift."""

    from deployment.monitoring import load_reference_data
    from src.data import load_cmapss
    from deployment.settings import DATA

    reference = load_reference_data()
    raw = load_cmapss(DATA / "raw" / "train_FD001.txt")

    current = raw.loc[
        raw["unit"] == 2,
        ["unit", "cycle", *[
            column for column in reference.columns
            if column not in {"unit", "cycle"}
        ]]
    ].head(50)

    result = check_sensor_drift(reference, current)

    assert (result["status"] == "Insufficient data").all()
    assert not (result["status"] == "Drift detected").any()
    assert (result["engine_count"] == 1).all()
    assert (result["sample_count"] == 50).all()


def test_engine_level_drift_detects_a_real_fleet_shift():
    """A consistent shift across enough engines should still be detected."""

    units = range(1, 21)
    cycles = range(1, 11)

    reference = pd.DataFrame([
        {
            "unit": unit,
            "cycle": cycle,
            "sensor_2": float(unit + cycle / 100),
        }
        for unit in units
        for cycle in cycles
    ])

    current = reference.copy()
    current["sensor_2"] += 100

    result = check_sensor_drift(reference, current)

    assert result.iloc[0]["status"] == "Drift detected"
    assert result.iloc[0]["drift_score"] == 1
    assert result.iloc[0]["engine_count"] == 20


def test_engine_level_matching_data_has_no_drift():
    """Matching engine-level summaries should not trigger drift."""

    reference = pd.DataFrame([
        {
            "unit": unit,
            "cycle": cycle,
            "sensor_2": float(unit + cycle / 100),
        }
        for unit in range(1, 21)
        for cycle in range(1, 11)
    ])

    result = check_sensor_drift(reference, reference.copy())

    assert result.iloc[0]["status"] == "No drift detected"
    assert result.iloc[0]["drift_score"] == 0
