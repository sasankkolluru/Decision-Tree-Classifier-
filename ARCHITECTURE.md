# Architecture

```text
data/raw/train.csv
        |
        v
Data validation
        |
        v
EDA + missing-value analysis
        |
        v
train/test split (stratified)
        |
        v
Feature engineering
        |
        v
Fit-on-train ColumnTransformer
  - median Age imputation
  - most-frequent Embarked imputation
  - MinMax scaling
  - One-Hot Encoding
        |
        v
Fit-on-train SelectKBest + chi2
        |
        v
DecisionTreeClassifier
        |
        v
Evaluation + MLflow + joblib + DVC metadata
        |
        v
FastAPI /predict endpoint
```

Git tracks source/configuration/DVC pointer files. DVC tracks dataset and model objects in `dvc_storage` or an optional remote.
