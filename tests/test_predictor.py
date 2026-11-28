"""End-to-end check of the saved models. Skipped until the notebook has been run (it creates models/)."""
import json

import pytest

from src.config import ALL_COLS
from tests.conftest import ROOT

MODEL_DIR = ROOT / "models"


@pytest.mark.skipif(not (MODEL_DIR / "model_config.json").exists(), reason="run the notebook first to create models/")
def test_predictor_returns_a_consistent_decision(fd001):
    from src.predictor import FailurePredictor
    _, test, _ = fd001
    predictor = FailurePredictor(MODEL_DIR)
    history = test[test["unit"] == 1][ALL_COLS]
    out = predictor.predict(history)
    assert 0.0 <= out["probability"] <= 1.0
    assert out["alert"] == (out["probability"] >= out["threshold"])
    assert set(out["members"]) == {"Random Forest (tuned)", "XGBoost (tuned)", "LSTM"}
    assert 0.0 <= predictor.predict_rul(history) <= json.loads((MODEL_DIR / "model_config.json").read_text())["rul_cap"]
