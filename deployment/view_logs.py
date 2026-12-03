"""Display recent prediction requests and basic API statistics."""

import sqlite3

import pandas as pd

from deployment.prediction_log import LOG_DB, initialize_log


def view_logs():
    """Read the prediction log and display recent activity."""

    initialize_log()

    with sqlite3.connect(LOG_DB, timeout=10) as connection:

        records = pd.read_sql_query(
            """
            SELECT *
            FROM prediction_logs
            ORDER BY id DESC
            """,
            connection
        )

    if records.empty:
        print("No prediction requests have been recorded.")
        return

    successful = records.loc[
        records["status_code"] == 200
    ]

    failed = records.loc[
        records["status_code"] >= 400
    ]

    print("\nAPI Monitoring Summary")
    print("-" * 40)

    print(f"Total requests: {len(records)}")
    print(f"Successful requests: {len(successful)}")
    print(f"Failed requests: {len(failed)}")

    print(
        f"Success rate: "
        f"{len(successful) / len(records):.2%}"
    )

    print(
        f"Average latency: "
        f"{records['latency_ms'].mean():.2f} ms"
    )

    if not successful.empty:

        print(
            f"Maintenance alerts: "
            f"{int(successful['maintenance_alert'].sum())}"
        )

    print("\nRecent Prediction Requests")
    print("-" * 40)

    columns = [
        "timestamp",
        "engine_id",
        "current_cycle",
        "model_version",
        "failure_probability",
        "maintenance_alert",
        "latency_ms",
        "status_code"
    ]

    print(
        records[columns].head(10).to_string(index=False)
    )


if __name__ == "__main__":
    view_logs()