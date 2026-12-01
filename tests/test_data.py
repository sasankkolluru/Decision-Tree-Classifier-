from pathlib import Path

import pandas as pd

from src.data.validation import validate_dataset
from src.features.engineering import engineer_features


def test_dataset_validation():
    frame = validate_dataset("data/raw/train.csv")
    assert frame.shape[0] == 891
    assert "Survived" in frame.columns
    assert set(frame["Survived"].unique()) == {0, 1}


def test_feature_engineering():
    frame = pd.DataFrame({
        "PassengerId": [1],
        "Survived": [1],
        "Pclass": [1],
        "Name": ["Braund, Mr. Owen"],
        "Sex": ["male"],
        "Age": [22],
        "SibSp": [1],
        "Parch": [0],
        "Ticket": ["A"],
        "Fare": [7.25],
        "Cabin": [None],
        "Embarked": ["S"],
    })
    engineered = engineer_features(frame)
    assert engineered.loc[0, "FamilySize"] == 2
    assert engineered.loc[0, "IsAlone"] == 0
    assert engineered.loc[0, "Title"] == "Mr"
