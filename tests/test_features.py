import pandas as pd
from sklearn.feature_selection import SelectKBest

from src.features.selection import make_chi2_selector
from src.data.preprocessing import build_preprocessor
from src.features.engineering import engineer_features


def test_chi2_selector_is_configured():
    selector = make_chi2_selector(k=5)
    assert isinstance(selector, SelectKBest)


def test_preprocessing_pipeline_handles_unknown_category():
    frame = pd.DataFrame({
        "Pclass": [1, 3],
        "Sex": ["male", "female"],
        "Age": [20, 30],
        "SibSp": [0, 1],
        "Parch": [0, 0],
        "Fare": [10, 20],
        "Embarked": ["S", "C"],
        "Name": ["Test, Mr. Person", "Test, Miss. Person"],
        "FamilySize": [1, 2],
        "IsAlone": [1, 0],
        "Title": ["Mr", "Miss"],
    })
    frame = engineer_features(frame)
    preprocessor = build_preprocessor("minmax")
    transformed = preprocessor.fit_transform(frame)
    assert transformed.shape[0] == 2
    assert (transformed >= 0).all()
