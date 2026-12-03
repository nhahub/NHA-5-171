"""Controlled retraining and model promotion using new engine data."""

import json
from pathlib import Path

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import xgboost as xgb

from mlflow import MlflowClient
from sklearn.model_selection import GroupShuffleSplit

from deployment.settings import (
    DATA,
    RUNTIME,
    MODEL_NAME,
    MODEL_ALIAS,
)
from deployment.tracking import configure_mlflow

from src.config import ALL_COLS, TARGET, SEED
from src.features import build_features
from src.evaluation import classification_metrics


# Persistent retraining directories
INCOMING_DIR = RUNTIME / "incoming"
PROCESSED_DIR = RUNTIME / "retraining" / "processed"

MIN_ENGINES = 10


def prepare_directories():
    """Create the directories used by the retraining workflow."""

    INCOMING_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def validate_new_data(frame, horizon):
    """Validate complete engine histories with confirmed failures."""

    required_columns = set(ALL_COLS + ["failure_observed"])

    if set(frame.columns) != required_columns:
        raise ValueError(
            "Incoming data must contain all raw FD001 columns "
            "and failure_observed."
        )

    if frame.empty:
        raise ValueError("Incoming data is empty.")

    frame = frame.apply(pd.to_numeric, errors="raise")

    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Missing or non-finite values detected.")

    # Keep new engine identifiers separate from historical FD001 IDs
    if (frame["unit"] <= 100).any():
        raise ValueError("New engine IDs must be greater than 100.")

    if (frame["unit"] % 1 != 0).any():
        raise ValueError("Engine IDs must be integers.")

    if frame["unit"].nunique() < MIN_ENGINES:
        raise ValueError(
            f"At least {MIN_ENGINES} new engines are required."
        )

    frame = frame.sort_values(
        ["unit", "cycle"]
    ).reset_index(drop=True)

    for engine_id, engine in frame.groupby("unit"):

        expected_cycles = list(range(1, len(engine) + 1))

        if engine["cycle"].tolist() != expected_cycles:
            raise ValueError(
                f"Engine {engine_id}: invalid cycle history."
            )

        if len(engine) <= horizon + 1:
            raise ValueError(
                f"Engine {engine_id}: insufficient history."
            )

        # A complete history must end with a confirmed failure
        expected_failures = [0] * (len(engine) - 1) + [1]

        if engine["failure_observed"].tolist() != expected_failures:
            raise ValueError(
                f"Engine {engine_id}: failure outcome not confirmed."
            )

    return frame


def prepare_features(frame, config):
    """Reuse the original feature engineering and target definition."""

    features = build_features(
        frame[ALL_COLS],
        sensor_cols=config["sensor_columns"]
    )

    final_cycle = features.groupby("unit")["cycle"].transform("max")

    remaining_life = final_cycle - features["cycle"]

    features[TARGET] = (
        remaining_life <= config["horizon"]
    ).astype(int)

    return features


def meets_promotion_criteria(champion, candidate, recall_target):
    """Determine whether the candidate qualifies for deployment."""

    return (
        candidate["f1"] > champion["f1"]
        and candidate["recall"] >= recall_target
        and candidate["recall"] >= champion["recall"]
    )


def retrain_model(path):
    """Train, evaluate, register and conditionally promote a candidate."""

    prepare_directories()

    path = Path(path)

    processed_path = PROCESSED_DIR / path.name

    if processed_path.exists():
        raise ValueError("This data batch has already been processed.")

    configure_mlflow()

    client = MlflowClient()

    # Retrieve the currently approved model
    champion_version = client.get_model_version_by_alias(
        MODEL_NAME,
        MODEL_ALIAS
    )

    champion = mlflow.xgboost.load_model(
        f"models:/{MODEL_NAME}/{champion_version.version}"
    )

    config_path = client.download_artifacts(
        champion_version.run_id,
        "configuration/model_config.json"
    )

    config = json.loads(
        Path(config_path).read_text(encoding="utf-8")
    )

    threshold = config["final_threshold"]
    feature_columns = config["feature_columns"]

    # Validate the genuinely new labelled engine histories
    incoming = validate_new_data(
        pd.read_csv(path),
        config["horizon"]
    )

    # Prevent previously processed engines from being reused
    previous_ids = set()

    for previous_file in PROCESSED_DIR.glob("*.csv"):

        previous_data = pd.read_csv(
            previous_file,
            usecols=["unit"]
        )

        previous_ids.update(previous_data["unit"].unique())

    if previous_ids.intersection(incoming["unit"].unique()):
        raise ValueError(
            "Incoming engine IDs overlap previously processed data."
        )

    new_features = prepare_features(incoming, config)

    # Separate new training and evaluation engines
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.3,
        random_state=SEED
    )

    train_indices, evaluation_indices = next(
        splitter.split(
            new_features,
            groups=new_features["unit"]
        )
    )

    new_train = new_features.iloc[train_indices]
    new_evaluation = new_features.iloc[evaluation_indices]

    # Reuse only the original training partition
    historical = pd.read_csv(
        DATA / "processed" / "train_preprocessed.csv"
    )

    historical = historical.loc[
        historical["split"] == "train"
    ]

    combined_train = pd.concat(
        [historical, new_train],
        ignore_index=True
    )

    # Preserve the original tuned XGBoost hyperparameters
    parameters = dict(config["best_params"]["xgboost"])

    parameters.update({
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "random_state": SEED,
        "n_jobs": 2
    })

    candidate = xgb.XGBClassifier(**parameters)

    candidate.fit(
        combined_train[feature_columns],
        combined_train[TARGET]
    )

    # Evaluate both models using the same unseen engine histories
    evaluation_x = new_evaluation[feature_columns]
    evaluation_y = new_evaluation[TARGET]

    champion_probability = champion.predict_proba(
        evaluation_x
    )[:, 1]

    candidate_probability = candidate.predict_proba(
        evaluation_x
    )[:, 1]

    champion_metrics = classification_metrics(
        evaluation_y,
        champion_probability,
        threshold
    )

    candidate_metrics = classification_metrics(
        evaluation_y,
        candidate_probability,
        threshold
    )

    qualified = meets_promotion_criteria(
        champion_metrics,
        candidate_metrics,
        config["recall_target"]
    )

    # Preserve the configuration required by the inference service
    candidate_config = dict(config)

    candidate_config["retraining_metrics"] = {
        "champion": champion_metrics,
        "candidate": candidate_metrics,
        "evaluation_source": "new_heldout_engines"
    }

    with mlflow.start_run(
        run_name=f"Retraining - {path.stem}"
    ):

        mlflow.set_tags({
            "origin": "new_confirmed_failure_data",
            "purpose": "automated_retraining",
            "promotion_qualified": str(qualified).lower(),
            "previous_champion": str(champion_version.version),
            "data_batch": path.name
        })

        mlflow.log_params(parameters)

        mlflow.log_param(
            "new_training_engines",
            new_train["unit"].nunique()
        )

        mlflow.log_param(
            "evaluation_engines",
            new_evaluation["unit"].nunique()
        )

        for name, value in champion_metrics.items():

            mlflow.log_metric(
                f"champion_{name}",
                float(value)
            )

        for name, value in candidate_metrics.items():

            mlflow.log_metric(
                f"candidate_{name}",
                float(value)
            )

        mlflow.log_dict(
            candidate_config,
            "configuration/model_config.json"
        )

        mlflow.log_dict(
            {
                "training_engines": [
                    int(value)
                    for value in new_train["unit"].unique()
                ],
                "evaluation_engines": [
                    int(value)
                    for value in new_evaluation["unit"].unique()
                ]
            },
            "evaluation/engine_split.json"
        )

        model_info = mlflow.xgboost.log_model(
            xgb_model=candidate,
            name="failure_classifier",
            registered_model_name=MODEL_NAME
        )

        candidate_version = str(
            model_info.registered_model_version
        )

        # Only an evaluated and qualified candidate is promoted
        if qualified:

            client.set_registered_model_alias(
                name=MODEL_NAME,
                alias=MODEL_ALIAS,
                version=candidate_version
            )

            mlflow.set_tag("promoted", "true")

        else:

            mlflow.set_tag("promoted", "false")

    # Preserve the processed data and prevent duplicate retraining
    path.rename(processed_path)

    result = {
        "candidate_version": candidate_version,
        "previous_champion": str(champion_version.version),
        "champion_f1": float(champion_metrics["f1"]),
        "candidate_f1": float(candidate_metrics["f1"]),
        "champion_recall": float(champion_metrics["recall"]),
        "candidate_recall": float(candidate_metrics["recall"]),
        "promoted": bool(qualified)
    }

    print(json.dumps(result, indent=2), flush=True)

    return result