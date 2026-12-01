import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.validation import validate_dataset
from src.features.engineering import engineer_features
from src.data.preprocessing import build_preprocessor
from src.features.selection import make_chi2_selector
from src.models.train import build_training_pipeline
from src.models.evaluate import evaluate_model
from src.models.predict import load_pipeline


def test_model_training_serialization(tmp_path):
    frame = engineer_features(validate_dataset("data/raw/train.csv"))
    columns = [
        "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare",
        "Embarked", "FamilySize", "IsAlone", "Title",
        "AgeBand", "FareBand", "SexPclass",
    ]
    x_train, x_test, y_train, y_test = train_test_split(
        frame[columns], frame["Survived"], test_size=0.2,
        random_state=42, stratify=frame["Survived"],
    )
    model = build_training_pipeline(
        build_preprocessor("minmax"),
        make_chi2_selector(k=10),
        {"criterion": "gini", "max_depth": 5, "class_weight": "balanced"},
        42,
    )
    model.fit(x_train, y_train)
    prediction = model.predict(x_test.iloc[:1])[0]
    assert prediction in (0, 1)
    import joblib
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    assert load_pipeline(path).predict(x_test.iloc[:1])[0] in (0, 1)
