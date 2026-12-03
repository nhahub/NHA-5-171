"""Shared paths and configuration for deployment services."""

import os
from pathlib import Path


# Project directories
ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DATA = ROOT / "data"

# Directory for databases, prediction logs and runtime artifacts
RUNTIME = Path(os.getenv("RUNTIME_DIR", str(ROOT / "runtime")))
RUNTIME.mkdir(parents=True, exist_ok=True)

# MLflow configuration
TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"
)

EXPERIMENT_NAME = "predictive-maintenance-fd001"
MODEL_NAME = "fd001-failure-30-xgboost"
MODEL_ALIAS = "champion"

# FastAPI configuration
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")