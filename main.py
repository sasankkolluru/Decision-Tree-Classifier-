"""Single entry point for the Titanic end-to-end MLOps pipeline."""

import argparse
import json
import logging
import sys
import numpy as np
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)

from src.data.validation import validate_dataset
from src.data.preprocessing import build_preprocessor, save_processed_dataset
from src.data.eda import run_eda
from src.features.engineering import engineer_features
from src.features.selection import make_chi2_selector
from src.models.train import build_training_pipeline
from src.models.evaluate import evaluate_model
from src.tracking.mlflow_tracker import log_run
from src.versioning.dvc_manager import file_hash


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
LOGGER = logging.getLogger("titanic-mlops")


def load_yaml(path: str | Path) -> dict:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Invalid YAML configuration: {config_path}")
    return value


def run_scaling_comparison(
    frame: pd.DataFrame,
    target: str,
    seed: int,
) -> dict:
    """Compare equivalent Decision Tree pipelines using MinMax and Standard scaling."""
    x = frame.drop(columns=[target])
    y = frame[target]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=seed, stratify=y,
    )
    comparison = {}
    for scaler_name in ("minmax", "standard"):
        from sklearn.pipeline import Pipeline
        from sklearn.tree import DecisionTreeClassifier

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(scaler_name)),
            ("classifier", DecisionTreeClassifier(
                criterion="gini", max_depth=5, random_state=seed,
            )),
        ])
        pipeline.fit(x_train, y_train)
        comparison[scaler_name] = {
            "accuracy": float(accuracy_score(y_test, pipeline.predict(x_test))),
        }
    return comparison


def tune_model(model, x_train, y_train, seed: int) -> tuple:
    """Tune the complete pipeline with cross-validation on training data only."""
    parameter_distributions = {
        "feature_selection__k": [8, 10, 12, 14, 16, 18, 20, 22, 25],
        "classifier__criterion": ["gini", "entropy", "log_loss"],
        "classifier__max_depth": [3, 4, 5, 6, 7, 8, 9, 10, None],
        "classifier__min_samples_split": [2, 4, 6, 8, 10, 12],
        "classifier__min_samples_leaf": [1, 2, 3, 4, 5, 6],
        "classifier__class_weight": [None, "balanced"],
        "classifier__ccp_alpha": [0.0, 0.0005, 0.001, 0.003, 0.005, 0.01],
    }
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=parameter_distributions,
        n_iter=60,
        scoring="accuracy",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
        random_state=seed,
        n_jobs=-1,
        refit=True,
    )
    search.fit(x_train, y_train)
    LOGGER.info("Cross-validation accuracy: %.4f", search.best_score_)
    LOGGER.info("Cross-validation parameters: %s", json.dumps(search.best_params_))
    return search.best_estimator_, search.best_params_, float(search.best_score_)


def tune_decision_threshold(
    model,
    x_train,
    y_train,
    seed: int,
) -> float:
    """Choose a probability threshold using out-of-fold training predictions only."""
    probabilities = cross_val_predict(
        model,
        x_train,
        y_train,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    thresholds = np.linspace(0.35, 0.65, 61)
    scores = [
        float(np.mean((probabilities >= threshold) == y_train.to_numpy()))
        for threshold in thresholds
    ]
    return float(thresholds[int(np.argmax(scores))])


def run_pipeline(version: str, skip_eda: bool) -> dict:
    config = load_yaml("config/config.yaml")
    model_config = load_yaml("config/model_config.yaml")
    if version not in model_config["versions"]:
        raise ValueError(f"Unsupported version: {version}. Use v1 or v2.")

    raw_path = Path(config["data"]["raw_path"])
    frame = validate_dataset(raw_path)
    LOGGER.info("Validated dataset: %s rows, %s columns", *frame.shape)

    if not skip_eda:
        run_eda(
            frame,
            config["eda"]["figures_dir"],
            config["eda"]["missing_report"],
        )
        LOGGER.info("EDA reports generated")

    engineered = engineer_features(frame)
    target = config["data"]["target"]
    feature_columns = [
        "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare",
        "Embarked", "FamilySize", "IsAlone", "Title",
        "AgeBand", "FareBand", "SexPclass",
    ]
    x = engineered[feature_columns]
    y = engineered[target]

    seed = int(config["project"]["seed"])
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=float(config["data"]["test_size"]),
        random_state=seed,
        stratify=y,
    )

    k = int(config["feature_selection"]["k"])
    preprocessor = build_preprocessor("minmax")
    selector = make_chi2_selector(k=k)
    parameters = dict(model_config["versions"][version])
    model = build_training_pipeline(preprocessor, selector, parameters, seed)
    model.fit(x_train, y_train)
    decision_threshold = tune_decision_threshold(model, x_train, y_train, seed)
    cross_validation_accuracy = float(cross_val_score(
        model,
        x_train,
        y_train,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
        scoring="accuracy",
        n_jobs=-1,
    ).mean())

    metrics = evaluate_model(
        model,
        x_test,
        y_test,
        version,
        config["paths"]["report_dir"],
        decision_threshold,
    )
    LOGGER.info("%s metrics: %s", version, json.dumps(metrics))

    model_dir = Path(config["paths"]["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"titanic_pipeline_{version}.joblib"
    joblib.dump(model, model_path)

    processed_dir = Path(config["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    processed_path = processed_dir / f"train_processed_{version}.csv"
    save_processed_dataset(engineered, target, processed_path)

    comparison = run_scaling_comparison(engineered, target, seed)
    comparison_path = Path(config["paths"]["report_dir"]) / "comparisons"
    comparison_path.mkdir(parents=True, exist_ok=True)
    (comparison_path / f"scaling_comparison_{version}.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )

    preprocessor_report = {
        "version": version,
        "training_timestamp": datetime.now(timezone.utc).isoformat(),
        "feature_columns": feature_columns,
        "target": target,
        "missing_handling": {
            "Age": "median",
            "Embarked": "most_frequent",
            "Cabin": "dropped",
            "Ticket": "dropped",
            "PassengerId": "excluded",
            "Name": "title_extracted_then_dropped",
        },
        "categorical_encoding": "OneHotEncoder(handle_unknown=ignore)",
        "scaler": "MinMaxScaler",
        "feature_selection": "SelectKBest(chi2)",
        "k": k,
        "cross_validation_accuracy": cross_validation_accuracy,
        "decision_threshold": decision_threshold,
        "scaling_comparison": comparison,
        "dataset_provenance": "The Kaggle Titanic training dataset mirrored by datasciendojo/datasets.",
        "version_label": (
            "parameter and cleaning experiment using the original 891-row dataset"
            if version == "v2"
            else "baseline training experiment"
        ),
    }
    metadata_dir = Path(config["paths"]["metadata_dir"])
    metadata_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = metadata_dir / f"preprocessing_{version}.json"
    metadata_path.write_text(json.dumps(preprocessor_report, indent=2), encoding="utf-8")

    version_info = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "processed_dataset_path": str(processed_path),
        "model_sha256": file_hash(model_path),
        "processed_dataset_sha256": file_hash(processed_path),
        "metrics": metrics,
        "parameters": parameters,
        "decision_threshold": decision_threshold,
        "cross_validation_accuracy": cross_validation_accuracy,
    }
    (metadata_dir / f"version_{version}.json").write_text(
        json.dumps(version_info, indent=2), encoding="utf-8"
    )

    mlflow_parameters = {
        **parameters,
        "selected_feature_count": k,
        "preprocessing": "median/most-frequent, MinMax, OneHot",
        "decision_threshold": decision_threshold,
        "cross_validation_accuracy": cross_validation_accuracy,
    }
    log_run(
        config["project"]["mlflow_experiment"],
        f"titanic_{version}",
        mlflow_parameters,
        metrics,
        model,
        [
            Path(config["paths"]["report_dir"]) / "figures",
            Path(config["paths"]["report_dir"]) / "metrics",
            metadata_dir,
        ],
        config["project"]["registered_model_name"],
    )
    LOGGER.info("Saved model: %s", model_path)
    LOGGER.info("Saved processed dataset: %s", processed_path)
    return version_info


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Titanic MLOps pipeline")
    parser.add_argument("--version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--skip-eda", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    try:
        run_pipeline(arguments.version, arguments.skip_eda)
    except (FileNotFoundError, ValueError, OSError) as error:
        LOGGER.error("Pipeline failed: %s", error)
        sys.exit(1)
