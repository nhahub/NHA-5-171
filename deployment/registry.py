
"""Register the selected classifier while preserving the existing champion."""

import json

import mlflow
import mlflow.xgboost
import xgboost as xgb

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from deployment.settings import MODELS, MODEL_ALIAS, MODEL_NAME
from deployment.tracking import configure_mlflow


def register_model():
    """Initialize the model registry without replacing an existing champion."""
    configure_mlflow()
    client = MlflowClient()

    # Preserve the current champion if one already exists.
    try:
        champion = client.get_model_version_by_alias(
            MODEL_NAME,
            MODEL_ALIAS,
        )
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise

        champion = None

    if champion is not None:
        print(f"Existing champion preserved: version {champion.version}")
        return

    # Existing versions without a champion require manual review.
    versions = client.search_model_versions(
        f"name = '{MODEL_NAME}'"
    )

    if versions:
        raise RuntimeError(
            "Registered versions exist, but no champion alias was found. "
            "Review the registry before assigning an alias."
        )

    # Load the original model configuration.
    config_path = MODELS / "model_config.json"

    config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    if config["final_model"] != "XGBoost (tuned)":
        raise ValueError("Unexpected selected model.")

    # Load the saved classifier without retraining.
    classifier = xgb.XGBClassifier()
    classifier.load_model(
        str(MODELS / "xgb_failure_30.json")
    )

    with mlflow.start_run(
        run_name="Selected XGBoost - Registration"
    ):
        mlflow.set_tags({
            "dataset": "NASA C-MAPSS FD001",
            "origin": "offline_model_evaluation",
            "training_performed": "false",
            "purpose": "model_registration",
        })

        mlflow.log_params(config["best_params"]["xgboost"])
        mlflow.log_param("failure_horizon", config["horizon"])
        mlflow.log_param("threshold", config["final_threshold"])
        mlflow.log_param(
            "feature_count",
            len(config["feature_columns"]),
        )

        # Record the original validation and test metrics.
        for stage in ("validation", "test"):
            for name, value in config[f"{stage}_metrics"].items():
                metric = name.replace(" ", "_").replace("@", "at")

                mlflow.log_metric(
                    f"{stage}_{metric}",
                    float(value),
                )

        # Store the configuration required by the inference pipeline.
        mlflow.log_artifact(
            str(config_path),
            artifact_path="configuration",
        )

        # Register the saved XGBoost classifier.
        info = mlflow.xgboost.log_model(
            xgb_model=classifier,
            name="failure_classifier",
            registered_model_name=MODEL_NAME,
        )

    # Assign the champion alias during initial registration only.
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias=MODEL_ALIAS,
        version=info.registered_model_version,
    )

    print(
        f"Registered {MODEL_NAME}, "
        f"version {info.registered_model_version}"
    )
    print(f"Champion alias: {MODEL_ALIAS}")


if __name__ == "__main__":
    register_model()
