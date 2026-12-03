"""Periodically check for new labelled engine data."""

import logging
import os
import time

from deployment.settings import RUNTIME

from deployment.retraining import (
    INCOMING_DIR,
    prepare_directories,
    retrain_model,
)


CHECK_INTERVAL = int(
    os.getenv("RETRAIN_INTERVAL_SECONDS", "60")
)

REJECTED_DIR = RUNTIME / "retraining" / "rejected"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


def check_incoming_data():
    """Process available labelled data batches."""

    prepare_directories()

    REJECTED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    files = sorted(INCOMING_DIR.glob("*.csv"))

    if not files:

        logger.info(
            "No new labelled engine data available."
        )

        return

    for path in files:

        logger.info(
            "Processing data batch: %s",
            path.name
        )

        try:

            result = retrain_model(path)

            if result["promoted"]:

                logger.info(
                    "Model version %s promoted.",
                    result["candidate_version"]
                )

            else:

                logger.info(
                    "Candidate did not meet promotion criteria."
                )

        except ValueError as error:

            logger.error(
                "Data batch rejected: %s",
                error
            )

            # Preserve invalid input for inspection
            path.rename(
                REJECTED_DIR / path.name
            )

        except Exception:

            logger.exception(
                "Retraining failed. Data batch retained for retry."
            )


def run_scheduler():
    """Continuously check for new labelled data."""

    logger.info("Automated retraining scheduler started.")

    while True:

        check_incoming_data()

        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    run_scheduler()