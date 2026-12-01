# Requirements Traceability

| Requirement | Implementation | Verification |
|---|---|---|
| A: EDA and preprocessing | `src/data/eda.py`, `src/data/preprocessing.py`, `main.py` | Run v1/v2; inspect `reports/` |
| B: Engineering, chi2, training | `src/features/engineering.py`, `src/features/selection.py`, `src/models/train.py` | `pytest -v` and metric reports |
| C: Git and DVC | `.gitignore`, `dvc.yaml`, `src/versioning/dvc_manager.py` | Git status, DVC metadata, `dvc push/pull` |
| D: MLflow experiments | `src/tracking/mlflow_tracker.py` | MLflow UI and registered model |
| E: Single-command pipeline | `main.py`, `config/*.yaml` | `python main.py --version v1/v2` |
| F: FastAPI serving | `app/main.py`, `app/schemas.py`, `app/monitoring.py` | API tests and Swagger |
| Docker | `Dockerfile`, `.dockerignore` | Build/run container |
| Testing | `tests/*.py` | `pytest -v` |
| Documentation | `README.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md` | Manual review |
