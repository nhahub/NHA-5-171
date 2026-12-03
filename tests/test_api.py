"""Integration tests for the predictive maintenance API."""

import json
import pytest
import xgboost as xgb

from fastapi.testclient import TestClient
from app.api import app

from src.config import ALL_COLS
from src.data import load_cmapss
from src.features import build_features

from deployment.settings import DATA, MODELS

@pytest.fixture(scope="module")
def client():
    """Start the API with its registered prediction model."""

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def payload():
    """Use actual readings from the first FD001 test engine."""

    data = load_cmapss(
        DATA / "raw" / "test_FD001.txt"
    )

    history = data.loc[
        data["unit"] == 1,
        ALL_COLS
    ].head(30)

    return {
        "engine_id": 1,
        "current_cycle": int(history["cycle"].iloc[-1]),
        "history": history.to_dict(orient="records")
    }


def test_health(client):
    """Verify that the registered model is available."""

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_prediction(client, payload):
    """Verify that the API returns a valid prediction."""

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert result["engine_id"] == payload["engine_id"]
    assert result["current_cycle"] == payload["current_cycle"]
    assert 0 <= result["failure_probability"] <= 1
    assert 0 <= result["estimated_rul"] <= 125

    expected_alert = (
        result["failure_probability"] >= result["threshold"]
    )

    assert result["maintenance_alert"] == expected_alert
    assert result["predicted_class"] == int(expected_alert)


def test_original_model_consistency(client, payload):
    """Compare the initial deployment with the original saved classifier."""

    import pandas as pd

    config = json.loads(
        (MODELS / "model_config.json").read_text()
    )

    original_model = xgb.XGBClassifier()

    original_model.load_model(
        str(MODELS / "xgb_failure_30.json")
    )

    history = pd.DataFrame(payload["history"])

    features = build_features(
        history,
        sensor_cols=config["sensor_columns"]
    )

    latest = features.iloc[[-1]][config["feature_columns"]]

    original_probability = float(
        original_model.predict_proba(latest)[0, 1]
    )

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    api_probability = response.json()["failure_probability"]

    assert api_probability == pytest.approx(
        original_probability,
        abs=1e-7
    )


def test_missing_sensor(client, payload):
    """Reject readings with missing sensor columns."""

    del payload["history"][0]["sensor_2"]

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_invalid_engine(client, payload):
    """Reject readings belonging to another engine."""

    payload["history"][0]["unit"] = 999

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_invalid_cycle_order(client, payload):
    """Reject unordered sensor history."""

    payload["history"][0], payload["history"][1] = (
        payload["history"][1],
        payload["history"][0]
    )

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_empty_history(client, payload):
    """Reject requests without sensor readings."""

    payload["history"] = []

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_first_cycle_prediction(client, payload):
    """Verify that predictions work at the first operating cycle."""

    payload["history"] = payload["history"][:1]
    payload["current_cycle"] = 1

    response = client.post("/predict", json=payload)

    assert response.status_code == 200


def test_unexpected_sensor_column(client, payload):
    """Reject an extra sensor field with HTTP 422."""

    payload["history"][0]["sensor_999"] = 1.0

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
