"""Activate newly approved MLflow model versions."""

import asyncio
import logging

import mlflow

from mlflow import MlflowClient

from deployment.settings import (
    TRACKING_URI,
    MODEL_NAME,
    MODEL_ALIAS,
)

from deployment.inference import InferenceService


logger = logging.getLogger(__name__)

CHECK_INTERVAL = 30


def get_approved_version():
    """Retrieve the model version assigned to the champion alias."""

    mlflow.set_tracking_uri(TRACKING_URI)

    client = MlflowClient()

    version = client.get_model_version_by_alias(
        MODEL_NAME,
        MODEL_ALIAS
    )

    return str(version.version)


async def monitor_model_version(app):
    """Load an approved model when the registry version changes."""

    while True:

        await asyncio.sleep(CHECK_INTERVAL)

        try:

            approved_version = await asyncio.to_thread(
                get_approved_version
            )

            current_service = app.state.inference

            if (
                current_service is None
                or current_service.model_version != approved_version
            ):

                # Load the new service before replacing the old one
                new_service = await asyncio.to_thread(
                    InferenceService
                )

                app.state.inference = new_service

                logger.info(
                    "Activated model version %s.",
                    new_service.model_version
                )

        except Exception:

            # Keep serving the previous model if activation fails
            logger.exception(
                "Model version check or activation failed."
            )