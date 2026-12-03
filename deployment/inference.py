"""Model loading and failure prediction for FD001 engines."""

import json
from pathlib import Path

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import xgboost as xgb

from mlflow import MlflowClient

from src.config import ALL_COLS
from src.features import build_features

from deployment.settings import (
    MODELS,
    TRACKING_URI,
    MODEL_NAME,
    MODEL_ALIAS,
)

class InferenceService:
    """Load the approved models and generate engine predictions."""

    def __init__(self):

        # Connect to the MLflow tracking server
        mlflow.set_tracking_uri(TRACKING_URI)

        client = MlflowClient()

        # Identify the approved classifier version
        model_version = client.get_model_version_by_alias(
            MODEL_NAME,
            MODEL_ALIAS
        )

        self.model_version = str(model_version.version)

        # Load the configuration associated with this model version
        config_path = client.download_artifacts(
            model_version.run_id,
            "configuration/model_config.json"
        )

        self.config = json.loads(
            Path(config_path).read_text(encoding="utf-8")
        )

        self.feature_columns = self.config["feature_columns"]
        self.sensor_columns = self.config["sensor_columns"]
        self.threshold = self.config["final_threshold"]

        # Load the exact registered classifier version
        model_uri = f"models:/{MODEL_NAME}/{self.model_version}"

        self.classifier = mlflow.xgboost.load_model(model_uri)

        # Load the original RUL regression model
        rul_config = self.config["rul"]

        self.rul_cap = rul_config["rul_cap"]

        self.rul_model = xgb.XGBRegressor()

        self.rul_model.load_model(
            str(MODELS / rul_config["file"])
        )

    def predict(self, history):
        """Predict failure probability and estimated remaining life."""

        # Convert raw readings to the original training format
        frame = pd.DataFrame(history)
        frame = frame[ALL_COLS]

        # Reuse the existing causal feature engineering pipeline
        features = build_features(
            frame,
            sensor_cols=self.sensor_columns
        )

        # Select the current cycle using the original feature order
        latest_features = features.iloc[[-1]][self.feature_columns]

        # Probability of failure within the next 30 cycles
        probability = float(
            self.classifier.predict_proba(latest_features)[0, 1]
        )

        # Apply the configured classification threshold
        alert = probability >= self.threshold

        # Estimate remaining useful life
        rul_prediction = self.rul_model.predict(latest_features)[0]

        estimated_rul = float(
            np.clip(rul_prediction, 0, self.rul_cap)
        )

        # Generate a maintenance recommendation
        if alert:
            recommendation = "Maintenance inspection recommended."
        else:
            recommendation = (
                "No immediate maintenance alert. Continue monitoring."
            )

        return {
            "engine_id": int(frame["unit"].iloc[-1]),
            "current_cycle": int(frame["cycle"].iloc[-1]),
            "failure_probability": probability,
            "threshold": self.threshold,
            "predicted_class": int(alert),
            "maintenance_alert": bool(alert),
            "recommendation": recommendation,
            "estimated_rul": estimated_rul,
            "model_name": self.config["final_model"],
            "model_version": self.model_version,
        }