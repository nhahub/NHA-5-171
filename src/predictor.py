"""Prediction service core: raw sensor history of one engine -> failure probability, alert and RUL.

Usage:
    predictor = FailurePredictor("models")
    result = predictor.predict(history_df)      # history_df: raw columns (unit, cycle, setting_*, sensor_*) up to now
    rul = predictor.predict_rul(history_df)
"""
import json
from pathlib import Path

import numpy as np

from .config import ALL_COLS
from .features import build_features
from .models import create_lstm_sequences


class FailurePredictor:
    """Loads the saved artifacts (see models/model_config.json) and reproduces the whole training pipeline on raw data."""

    def __init__(self, model_dir="models"):
        import joblib
        import xgboost as xgb
        from tensorflow import keras
        self.dir = Path(model_dir)
        self.cfg = json.loads((self.dir / "model_config.json").read_text())
        self.features = self.cfg["feature_columns"]
        self.sensors = self.cfg["sensor_columns"]
        self.seq_len = self.cfg["lstm"]["seq_len"]
        self.rf = joblib.load(self.dir / "rf_failure_30.joblib")
        self.xgb = xgb.XGBClassifier()
        self.xgb.load_model(str(self.dir / "xgb_failure_30.json"))
        self.lstm = keras.models.load_model(self.dir / "lstm_failure_30.keras")
        self.scaler = joblib.load(self.dir / "lstm_scaler.joblib")
        self._rul = None

    def _features(self, history):
        return build_features(history[ALL_COLS], sensor_cols=self.sensors)

    def member_probabilities(self, history, feats=None):
        feats = self._features(history) if feats is None else feats
        last = feats.iloc[[-1]][self.features]
        window = create_lstm_sequences(feats, self.scaler.transform(feats[self.features]), self.seq_len, last_only=True)
        return {"Random Forest (tuned)": float(self.rf.predict_proba(last)[0, 1]),
                "XGBoost (tuned)": float(self.xgb.predict_proba(last)[0, 1]),
                "LSTM": float(self.lstm.predict(window, verbose=0).ravel()[0])}

    def combine(self, members):
        name = self.cfg["final_model"]
        if name in members:
            return members[name]
        order = self.cfg["ensemble_members"]
        if name == "Ensemble: soft vote":
            return float(np.mean([members[m] for m in order]))
        z = np.array([np.log(np.clip(members[m], 1e-6, 1 - 1e-6) / (1 - np.clip(members[m], 1e-6, 1 - 1e-6))) for m in order])
        s = self.cfg["stacker"]
        return float(1 / (1 + np.exp(-(np.dot(s["coef"], z) + s["intercept"]))))

    def predict(self, history):
        """history: DataFrame with the raw columns of ONE engine, up to the current cycle (at least one row)."""
        members = self.member_probabilities(history)
        prob = self.combine(members)
        thr = self.cfg["final_threshold"]
        return {"probability": prob, "threshold": thr, "alert": bool(prob >= thr), "members": members}

    def predict_rul(self, history):
        import joblib
        import xgboost as xgb
        from tensorflow import keras
        rc = self.cfg["rul"]
        feats = self._features(history)
        if self._rul is None:
            if rc["model"] == "Random Forest":
                self._rul = joblib.load(self.dir / rc["file"])
            elif rc["model"] == "XGBoost":
                self._rul = xgb.XGBRegressor()
                self._rul.load_model(str(self.dir / rc["file"]))
            else:
                self._rul = (keras.models.load_model(self.dir / rc["file"]), joblib.load(self.dir / rc["scaler"]))
        if rc["model"] == "LSTM":
            model, scaler = self._rul
            window = create_lstm_sequences(feats, scaler.transform(feats[self.features]), self.seq_len, last_only=True)
            out = float(model.predict(window, verbose=0).ravel()[0]) * rc["rul_cap"]
        else:
            out = float(self._rul.predict(feats.iloc[[-1]][self.features])[0])
        return float(np.clip(out, 0, rc["rul_cap"]))
