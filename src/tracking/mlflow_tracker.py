from pathlib import Path
from typing import Mapping

import mlflow
import mlflow.sklearn


def log_run(
    experiment_name: str,
    run_name: str,
    parameters: Mapping[str, object],
    metrics: Mapping[str, float],
    model,
    artifact_dirs: list[str | Path],
    registered_model_name: str,
) -> str:
    """Log parameters, metrics, plots, model, and register the selected model."""
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(dict(parameters))
        mlflow.log_metrics(dict(metrics))
        for directory in artifact_dirs:
            path = Path(directory)
            if path.exists():
                mlflow.log_artifacts(str(path), artifact_path=path.name)
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=registered_model_name,
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.feature_selection._univariate_selection.chi2",
                "sklearn.tree._tree.Tree",
            ],
        )
        return run.info.run_id
