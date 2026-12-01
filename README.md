# Titanic Survival Prediction - End-to-End MLOps

## Project overview

This project implements a reproducible Titanic survival classifier using a scikit-learn Decision Tree. It includes EDA, preprocessing, Chi-Square selection, MLflow tracking, DVC versioning, FastAPI serving, Docker packaging, and pytest quality checks.

## Problem statement

Predict whether a passenger survived the Titanic disaster (`Survived=1`) or did not (`Survived=0`) using passenger attributes.

## Objectives

- Prevent preprocessing and feature-selection data leakage.
- Compare Decision Tree behavior with MinMax and Standard scaling.
- Track and compare reproducible model versions v1 and v2.
- Serve the serialized preprocessing and classification pipeline through FastAPI.
- Package and test the application with Docker.

## Technology stack

Python, pandas, NumPy, scikit-learn, SciPy, matplotlib, seaborn, MLflow, DVC, FastAPI, Pydantic, Uvicorn, Docker, pytest.

## System architecture

```text
Raw CSV -> Validation -> EDA -> Feature Engineering -> Train/Test Split
        -> Fit-on-train ColumnTransformer -> Chi2 Selection
        -> Decision Tree -> Evaluation -> MLflow
        -> Joblib artifacts + CSV/DVC metadata -> FastAPI
```

## Folder structure

```text
data/raw, data/processed, data/versions
artifacts/models, artifacts/preprocessors, artifacts/metadata
config
src/data, src/features, src/models, src/tracking, src/versioning
app
tests
reports/figures, reports/metrics, reports/comparisons
notebooks
dvc_storage
```

## Dataset

The project uses the 891-row Kaggle Titanic training dataset. Kaggle credentials were unavailable during setup, so `train.csv` was populated from the public datasciencedojo mirror. Verify the file at `data/raw/train.csv`.

Manual Kaggle download:

1. Download `train.csv` from the Kaggle Titanic competition.
2. Create `data/raw/`.
3. Save the file as `data/raw/train.csv`.

No synthetic passenger observations are added to the dataset.

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## QUICK START – COMMANDS TO EXECUTE

Run commands in this order from the project root.

```powershell
# 1. Enter project directory
cd "C:\Users\SASANK KOLLURU\OneDrive\Desktop\Raghu mlops"

# 2. Create virtual environment
python -m venv .venv

# 3. Activate
.\.venv\Scripts\Activate.ps1

# 4. Install dependencies
python -m pip install -r requirements.txt

# 5. Place downloaded dataset
# Save Kaggle train.csv to data/raw/train.csv

# 6. Initialize Git and DVC
git init
dvc init

# 7. Configure DVC local remote
dvc remote add -d localstore dvc_storage

# 8. Run baseline
python main.py --version v1

# 9. Run version 2
python main.py --version v2

# 10. Compare runs
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# 11. Start API
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

# 12. Test API
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/model-info
curl -X POST http://127.0.0.1:8000/predict `
  -H "Content-Type: application/json" `
  -d '{"Pclass":3,"Sex":"female","Age":24,"SibSp":0,"Parch":0,"Fare":7.25,"Embarked":"S","Name":"Test, Miss. Passenger"}'

# 13. Run tests
pytest -v

# 14. Build and run Docker
docker build -t titanic-mlops .
docker run --rm -p 8000:8000 titanic-mlops

# 15. Push DVC artifacts
dvc push

# 16. Restore v1
git checkout <v1-git-tag>
dvc pull

# 17. Restore v2
git checkout <v2-git-tag>
dvc pull
```

## v1 and v2

v1 is the selected model: Gini criterion, maximum depth 5, balanced class weights,
cost-complexity pruning, engineered Age/Fare and interaction features, and a
cross-validation-derived probability threshold. It achieved 83.80% held-out
accuracy and 0.8526 ROC-AUC. v2 achieved 80.45% accuracy and 0.8262 ROC-AUC.

v2 changes the criterion to entropy, maximum depth to 8, minimum split to 4, and minimum leaf size to 2. It does not add records; it is an accurately labeled parameter experiment using the original dataset. The superior version should be chosen by validation metrics, not release order.

## EDA and preprocessing

EDA includes shape, dtypes, missing values, duplicates, target distribution, numerical and categorical distributions, correlations, and survival breakdowns. Cabin is dropped, Ticket and PassengerId are excluded, Name becomes Title and is dropped, Age uses median imputation, and Embarked uses mode imputation. One-Hot Encoding uses `handle_unknown="ignore"`.

All fitting occurs after a stratified train/test split.

## Feature selection

SelectKBest with chi2 is applied after MinMax scaling to ensure non-negative values. The selected count and scores are recorded in metadata and MLflow.

## Evaluation

- Accuracy: fraction of all predictions that are correct.
- Precision: fraction of positive predictions that are correct.
- Recall: fraction of actual survivors found.
- F1: balance of precision and recall.
- ROC-AUC: probability-ranking quality across thresholds.

The actual v1/v2 test metrics are available in `reports/metrics/`.

## MLflow

Run:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open `http://127.0.0.1:5000`. The experiment is `Titanic_Decision_Tree_Experiments`; models register under `Titanic_Survival_Classifier`.

## Git and DVC

Git tracks code and DVC metadata; DVC tracks artifact object data. Restore an artifact version with the corresponding Git commit/tag and `dvc pull`.

## FastAPI endpoints

- `GET /health`: service and model-loading status.
- `GET /model-info`: model name, version, algorithm, timestamp, and feature names.
- `POST /predict`: passenger details and a survival response.
- `GET /metrics`: Prometheus-compatible request counters and latency.

Swagger UI: `http://127.0.0.1:8000/docs`

## Docker

The container runs a non-root user and exposes port 8000. Package trained model artifacts inside the image or mount `artifacts/models` over `/app/artifacts/models` with a Docker volume.

## Testing

```powershell
pytest -v
```

The suite covers validation, feature engineering, preprocessing, selection, training, serialization, and API endpoints.

## Troubleshooting

- Missing dataset: place a valid Kaggle-style `train.csv` in `data/raw/`.
- Missing model: run `python main.py --version v1` or v2.
- DVC executable unavailable: activate `.venv` before running DVC.
- MLflow registry database: use `sqlite:///mlflow.db` as a backend URI.

## Limitations and future improvements

The baseline intentionally uses a single stratified split. Future work includes cross-validation, hyperparameter search, drift detection, calibration, and CI/CD deployment.
