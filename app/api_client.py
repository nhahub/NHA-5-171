"""HTTP client for the predictive maintenance API."""
import requests
from deployment.settings import API_URL
from src.config import ALL_COLS

def get_health():
    """Check API availability and deployed model information."""
    response = requests.get(
        f"{API_URL}/health",
        timeout=5
    )
    response.raise_for_status()
    return response.json()

def get_prediction(history):
    """Send available engine sensor history to the prediction API."""
    # Send only the raw columns required by the prediction pipeline
    history = history[ALL_COLS]
    payload = {
        "engine_id": int(history["unit"].iloc[-1]),
        "current_cycle": int(history["cycle"].iloc[-1]),
        "history": history.to_dict(orient="records")
    }
    response = requests.post(
        f"{API_URL}/predict",
        json=payload,
        timeout=60
    )
    response.raise_for_status()
    return response.json()