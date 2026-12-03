"""MLflow experiment tracking configuration."""
import mlflow
from deployment.settings import TRACKING_URI, EXPERIMENT_NAME

def configure_mlflow():
    """Connect to the tracking server and select the project experiment."""
    mlflow.set_tracking_uri(TRACKING_URI)
    return mlflow.set_experiment(EXPERIMENT_NAME)