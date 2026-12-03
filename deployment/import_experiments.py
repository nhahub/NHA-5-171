"""Import saved evaluations into MLflow with model and data provenance."""

import hashlib
import json
import re

import mlflow
import pandas as pd
from mlflow import MlflowClient

from deployment.settings import MODELS, ROOT
from deployment.tracking import configure_mlflow
from src.config import SEED


CLASSIFICATION_ARTIFACTS = {
    "Random Forest (tuned)": ["rf_failure_30.joblib"],
    "XGBoost (tuned)": ["xgb_failure_30.json"],
    "LSTM": ["lstm_failure_30.keras", "lstm_scaler.joblib"],
    "Ensemble: soft vote": [
        "rf_failure_30.joblib",
        "xgb_failure_30.json",
        "lstm_failure_30.keras",
        "lstm_scaler.joblib",
    ],
    "Ensemble: stacking": [
        "rf_failure_30.joblib",
        "xgb_failure_30.json",
        "lstm_failure_30.keras",
        "lstm_scaler.joblib",
        "stacker.joblib",
    ],
}

RUL_ARTIFACTS = {
    # Only the XGBoost RUL model is saved in the submitted project.
    "XGBoost": ["rul_xgb.json"],
}


def sha256_file(path):
    """Return a stable SHA-256 hash without loading the whole file in memory."""

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def build_provenance():
    """Build dataset, engine-split and feature-code version information."""

    dataset_files = [
        ROOT / "data" / "raw" / "train_FD001.txt",
        ROOT / "data" / "raw" / "test_FD001.txt",
        ROOT / "data" / "raw" / "RUL_FD001.txt",
    ]

    processed_path = ROOT / "data" / "processed" / "train_preprocessed.csv"
    feature_files = [
        ROOT / "src" / "features.py",
        ROOT / "src" / "config.py",
    ]
    config_path = MODELS / "model_config.json"

    required_paths = dataset_files + [processed_path, config_path] + feature_files
    missing_paths = [path for path in required_paths if not path.is_file()]

    if missing_paths:
        missing_names = [str(path.relative_to(ROOT)) for path in missing_paths]
        raise FileNotFoundError(
            "Cannot record MLflow provenance; required files are missing: "
            + ", ".join(missing_names)
        )

    dataset_hashes = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in dataset_files
    }

    processed_hash = sha256_file(processed_path)

    feature_hashes = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in feature_files
    }

    split_frame = pd.read_csv(
        processed_path,
        usecols=["unit", "split"]
    )

    train_ids = sorted(
        int(value)
        for value in split_frame.loc[
            split_frame["split"] == "train", "unit"
        ].unique()
    )

    validation_ids = sorted(
        int(value)
        for value in split_frame.loc[
            split_frame["split"] == "validation", "unit"
        ].unique()
    )

    dataset_digest = hashlib.sha256(
        json.dumps(dataset_hashes, sort_keys=True).encode("utf-8")
    ).hexdigest()

    feature_digest = hashlib.sha256(
        json.dumps(feature_hashes, sort_keys=True).encode("utf-8")
    ).hexdigest()

    split_payload = {
        "strategy": "GroupShuffleSplit by engine",
        "test_size": 0.20,
        "random_seed": SEED,
        "training_engine_count": len(train_ids),
        "validation_engine_count": len(validation_ids),
        "training_engine_ids": train_ids,
        "validation_engine_ids": validation_ids,
        "processed_training_file_sha256": processed_hash,
    }

    split_digest = hashlib.sha256(
        json.dumps(split_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()

    return {
        "dataset": "NASA C-MAPSS FD001",
        "dataset_version": f"fd001-{dataset_digest[:16]}",
        "split_version": f"engine-grouped-seed-{SEED}-{split_digest[:16]}",
        "feature_version": f"features-{feature_digest[:16]}",
        "dataset_file_sha256": dataset_hashes,
        "feature_file_sha256": feature_hashes,
        "model_config_sha256": sha256_file(config_path),
        "split": split_payload,
    }


def _artifact_paths(model_name, task):
    """Return the saved artifacts that belong to a reported model."""

    if task == "classification":
        filenames = CLASSIFICATION_ARTIFACTS.get(model_name, [])
    else:
        filenames = RUL_ARTIFACTS.get(model_name, [])

    return [MODELS / filename for filename in filenames]


def _safe_metric_name(name):
    """Convert a report column into an MLflow-compatible metric name."""

    return re.sub(r"[^A-Za-z0-9_]+", "_", str(name)).strip("_")


def _log_common_provenance(provenance):
    """Attach the common dataset, split, feature and source provenance."""

    mlflow.set_tags({
        "dataset": provenance["dataset"],
        "data_version": provenance["dataset_version"],
        "split_version": provenance["split_version"],
        "feature_version": provenance["feature_version"],
        "split_strategy": "engine_grouped_80_20",
        "random_seed": str(SEED),
        "origin": "offline_model_evaluation",
        "source_type": "historical_offline_evaluation",
        "training_performed": "false",
    })

    mlflow.log_dict(
        provenance,
        "provenance/experiment_provenance.json"
    )

    mlflow.log_artifact(
        str(MODELS / "model_config.json"),
        artifact_path="configuration"
    )

    mlflow.log_artifact(
        str(ROOT / "src" / "features.py"),
        artifact_path="source"
    )

    mlflow.log_artifact(
        str(ROOT / "src" / "config.py"),
        artifact_path="source"
    )


def _log_model_artifacts(model_name, task):
    """Log saved model files and record any missing model artifact honestly."""

    expected_paths = _artifact_paths(model_name, task)
    existing_paths = [path for path in expected_paths if path.is_file()]

    for path in existing_paths:
        mlflow.log_artifact(
            str(path),
            artifact_path="model_artifacts"
        )

    manifest = {
        "model_name": model_name,
        "task": task,
        "expected_artifacts": [path.name for path in expected_paths],
        "logged_artifacts": [path.name for path in existing_paths],
        "missing_artifacts": [
            path.name for path in expected_paths if not path.is_file()
        ],
        "artifact_complete": (
            bool(expected_paths)
            and len(existing_paths) == len(expected_paths)
        ),
    }

    mlflow.log_dict(
        manifest,
        "provenance/model_artifact_manifest.json"
    )

    mlflow.set_tags({
        "model_artifact_available": str(bool(existing_paths)).lower(),
        "provenance_complete": str(manifest["artifact_complete"]).lower(),
        "import_complete": "true",
    })

    return manifest


def _get_existing_runs(client, experiment_id):
    """Index imported runs so reruns backfill instead of duplicating them."""

    runs = client.search_runs(
        [experiment_id],
        filter_string="tags.origin = 'offline_model_evaluation'",
        max_results=10000,
    )

    indexed = {}

    for run in runs:
        stage = run.data.tags.get("evaluation_stage")
        key = (run.info.run_name, stage)

        current = indexed.get(key)

        if current is None or run.info.start_time > current.info.start_time:
            indexed[key] = run

    return indexed


def _open_run(run_name, existing_run=None):
    """Resume an incomplete historical run or create it once."""

    if existing_run is not None:
        return mlflow.start_run(run_id=existing_run.info.run_id)

    return mlflow.start_run(run_name=run_name)


def _import_classification_table(path, stage, config, provenance, existing_runs):
    """Import one classification result table with full artifact provenance."""

    imported_count = 0

    for _, row in pd.read_csv(path).iterrows():
        model_name = str(row["Model"])
        run_name = f"{model_name} - {stage}"
        key = (run_name, stage)
        existing_run = existing_runs.get(key)

        if (
            existing_run is not None
            and existing_run.data.tags.get("import_complete") == "true"
        ):
            print(f"Already imported with provenance: {run_name}")
            continue

        if existing_run is not None:
            print(f"Backfilling provenance: {run_name}")
        else:
            print(f"Importing: {run_name}")

        with _open_run(run_name, existing_run):
            mlflow.set_tag("evaluation_stage", stage)
            mlflow.set_tag("task", "failure_within_30_cycles")
            mlflow.set_tag("selected_model", str(model_name == config["final_model"]).lower())

            _log_common_provenance(provenance)

            mlflow.log_param("algorithm", model_name)
            mlflow.log_param("failure_horizon", config["horizon"])
            mlflow.log_param("threshold", float(row["threshold"]))

            parameters = {
                "Random Forest (tuned)": config["best_params"]["random_forest"],
                "XGBoost (tuned)": config["best_params"]["xgboost"],
                "LSTM": config["lstm"]["config"],
            }.get(model_name, {})

            clean_parameters = {
                name: value
                for name, value in parameters.items()
                if value is not None
            }

            if clean_parameters:
                mlflow.log_params(clean_parameters)

            for column, value in row.items():
                if column in ("Model", "threshold") or pd.isna(value):
                    continue

                if isinstance(value, bool) or type(value).__name__ == "bool_":
                    mlflow.log_param(column, str(bool(value)))
                elif pd.api.types.is_number(value):
                    mlflow.log_metric(
                        _safe_metric_name(column),
                        float(value)
                    )

            mlflow.log_artifact(
                str(path),
                artifact_path="evaluation"
            )

            manifest = _log_model_artifacts(model_name, "classification")

            if not manifest["artifact_complete"]:
                print(
                    f"WARNING: saved model artifact is incomplete for {model_name}: "
                    f"{manifest['missing_artifacts']}"
                )

        imported_count += 1

    return imported_count


def _import_rul_table(path, provenance, existing_runs):
    """Import secondary RUL results without inventing missing model artifacts."""

    imported_count = 0

    for _, row in pd.read_csv(path).iterrows():
        stage = str(row["set"])
        model_name = str(row["model"])
        run_name = f"RUL - {model_name} - {stage}"
        key = (run_name, stage)
        existing_run = existing_runs.get(key)

        if (
            existing_run is not None
            and existing_run.data.tags.get("import_complete") == "true"
        ):
            print(f"Already imported with provenance: {run_name}")
            continue

        with _open_run(run_name, existing_run):
            mlflow.set_tag("evaluation_stage", stage)
            mlflow.set_tag("task", "remaining_useful_life")
            _log_common_provenance(provenance)

            mlflow.log_param("algorithm", model_name)
            mlflow.log_param("rul_cap", 125)

            mlflow.log_metric("MAE", float(row["MAE"]))
            mlflow.log_metric("RMSE", float(row["RMSE"]))
            mlflow.log_metric("NASA_score", float(row["NASA score"]))

            mlflow.log_artifact(
                str(path),
                artifact_path="evaluation"
            )

            manifest = _log_model_artifacts(model_name, "rul")

            if not manifest["artifact_complete"]:
                print(
                    f"NOTE: no saved RUL model artifact is available for "
                    f"{model_name}; this historical result remains marked "
                    "as incomplete for artifact provenance."
                )

        imported_count += 1

    return imported_count


def import_experiments():
    """Import offline results once and backfill artifacts on older runs."""

    experiment = configure_mlflow()
    client = MlflowClient()
    existing_runs = _get_existing_runs(client, experiment.experiment_id)

    config = json.loads(
        (MODELS / "model_config.json").read_text(encoding="utf-8")
    )

    provenance = build_provenance()
    tables = ROOT / "reports" / "tables"

    evaluation_files = {
        "cross_validation": "model_comparison_cv.csv",
        "validation": "model_comparison_validation.csv",
        "test": "test_results.csv",
    }

    total_imported = 0

    for stage, filename in evaluation_files.items():
        path = tables / filename
        total_imported += _import_classification_table(
            path,
            stage,
            config,
            provenance,
            existing_runs,
        )

        # Refresh the index so a later call in this process cannot duplicate it.
        existing_runs = _get_existing_runs(client, experiment.experiment_id)

    rul_path = tables / "rul_regression_comparison.csv"
    total_imported += _import_rul_table(
        rul_path,
        provenance,
        existing_runs,
    )

    print(
        "MLflow historical evaluation import complete. "
        f"New/backfilled runs: {total_imported}."
    )
    print(
        "Classification runs include model artifacts, model configuration, "
        "dataset hashes, engine split manifest and feature-code hashes."
    )


if __name__ == "__main__":
    import_experiments()
