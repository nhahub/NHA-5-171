"""Restore an earlier registered model version."""

import argparse

from mlflow import MlflowClient

from deployment.settings import MODEL_NAME, MODEL_ALIAS
from deployment.tracking import configure_mlflow


def rollback_model(version):
    """Assign the champion alias to an earlier model version."""

    configure_mlflow()

    client = MlflowClient()

    model = client.get_model_version(
        MODEL_NAME,
        str(version)
    )

    # Ensure the version has the configuration needed for inference
    client.download_artifacts(
        model.run_id,
        "configuration/model_config.json"
    )

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias=MODEL_ALIAS,
        version=str(version)
    )

    print(
        f"Champion alias restored to model version {version}."
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Restore a registered model version."
    )

    parser.add_argument(
        "version",
        type=int,
        help="Registered model version to activate."
    )

    arguments = parser.parse_args()

    rollback_model(arguments.version)