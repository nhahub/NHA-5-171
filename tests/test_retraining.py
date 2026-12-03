"""Tests for retraining data validation and model promotion."""

import pandas as pd
import pytest

from src.config import ALL_COLS

from deployment.retraining import (
    validate_new_data,
    meets_promotion_criteria,
)


def test_missing_required_columns():
    """Reject incomplete incoming data."""

    frame = pd.DataFrame({
        "unit": [101],
        "cycle": [1]
    })

    with pytest.raises(ValueError):
        validate_new_data(frame, horizon=30)


def test_historical_engine_rejected():
    """Reject historical FD001 engine identifiers."""

    row = {
        column: 0
        for column in ALL_COLS
    }

    row["unit"] = 1
    row["cycle"] = 1
    row["failure_observed"] = 1

    frame = pd.DataFrame([row])

    with pytest.raises(ValueError, match="greater than 100"):
        validate_new_data(frame, horizon=30)


def test_insufficient_engines():
    """Require enough independent new engine histories."""

    row = {
        column: 0
        for column in ALL_COLS
    }

    row["unit"] = 101
    row["cycle"] = 1
    row["failure_observed"] = 1

    frame = pd.DataFrame([row])

    with pytest.raises(ValueError, match="new engines"):
        validate_new_data(frame, horizon=30)


def test_improved_candidate_is_qualified():
    """Accept a candidate that satisfies all promotion criteria."""

    champion = {
        "f1": 0.88,
        "recall": 0.90
    }

    candidate = {
        "f1": 0.92,
        "recall": 0.93
    }

    assert meets_promotion_criteria(
        champion,
        candidate,
        recall_target=0.85
    )


def test_lower_f1_is_rejected():
    """Reject a candidate with worse F1-score."""

    champion = {
        "f1": 0.90,
        "recall": 0.90
    }

    candidate = {
        "f1": 0.87,
        "recall": 0.92
    }

    assert not meets_promotion_criteria(
        champion,
        candidate,
        recall_target=0.85
    )


def test_lower_recall_is_rejected():
    """Reject improved F1 when failure recall decreases."""

    champion = {
        "f1": 0.88,
        "recall": 0.95
    }

    candidate = {
        "f1": 0.92,
        "recall": 0.90
    }

    assert not meets_promotion_criteria(
        champion,
        candidate,
        recall_target=0.85
    )


def test_minimum_recall_is_required():
    """Reject a candidate below the minimum recall requirement."""

    champion = {
        "f1": 0.75,
        "recall": 0.70
    }

    candidate = {
        "f1": 0.80,
        "recall": 0.80
    }

    assert not meets_promotion_criteria(
        champion,
        candidate,
        recall_target=0.85
    )