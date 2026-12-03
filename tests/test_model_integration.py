"""Verify deployment consistency with the original prediction pipeline."""

import pytest

from fastapi.testclient import TestClient

from app.api import app
from deployment.settings import DATA, MODELS

from src.config import ALL_COLS
from src.data import load_cmapss
from src.predictor import FailurePredictor


@pytest.fixture(scope="module")
def client():
    """Initialize the deployed prediction service."""

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def original_predictor():
    """Load the original trained prediction pipeline."""

    return FailurePredictor(MODELS)


@pytest.fixture(scope="module")
def test_data():
    """Load the recorded FD001 test-engine measurements."""

    return load_cmapss(
        DATA / "raw" / "test_FD001.txt"
    )


@pytest.mark.parametrize("engine_id", [1, 37, 100])
@pytest.mark.parametrize("stage", ["first", "middle", "last"])
def test_model_integration(
    client,
    original_predictor,
    test_data,
    engine_id,
    stage
):
    """Compare deployed predictions with the original trained models."""

    # Retrieve the selected engine's recorded history
    engine_data = test_data.loc[
        test_data["unit"] == engine_id,
        ALL_COLS
    ].sort_values("cycle")

    max_cycle = int(engine_data["cycle"].max())

    # Test different stages of the recorded operating history
    if stage == "first":
        current_cycle = 1

    elif stage == "middle":
        current_cycle = max_cycle // 2

    else:
        current_cycle = max_cycle

    # Exclude all readings after the selected operating cycle
    history = engine_data.loc[
        engine_data["cycle"] <= current_cycle
    ].copy()

    # Generate predictions using the original pipeline
    original_result = original_predictor.predict(history)

    original_rul = original_predictor.predict_rul(history)

    # Generate predictions using the deployed API
    payload = {
        "engine_id": engine_id,
        "current_cycle": current_cycle,
        "history": history.to_dict(orient="records")
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    deployed_result = response.json()

    # Verify failure probability
    assert deployed_result["failure_probability"] == pytest.approx(
        original_result["probability"],
        abs=1e-7
    )

    # Verify classification threshold and maintenance decision
    assert deployed_result["threshold"] == original_result["threshold"]

    assert deployed_result["maintenance_alert"] == original_result["alert"]

    assert deployed_result["predicted_class"] == int(
        original_result["alert"]
    )

    # Verify estimated remaining useful life
    assert deployed_result["estimated_rul"] == pytest.approx(
        original_rul,
        abs=1e-5
    )

    # Verify engine information and model identity
    assert deployed_result["engine_id"] == engine_id

    assert deployed_result["current_cycle"] == current_cycle

    assert deployed_result["model_name"] == (
        original_predictor.cfg["final_model"]
    )

    assert deployed_result["model_version"]