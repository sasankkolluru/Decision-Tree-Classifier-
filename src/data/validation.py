from pathlib import Path
import pandas as pd


REQUIRED_COLUMNS = {
    "PassengerId", "Survived", "Pclass", "Name", "Sex", "Age",
    "SibSp", "Parch", "Ticket", "Fare", "Cabin", "Embarked",
}


def validate_dataset(path: str | Path) -> pd.DataFrame:
    """Load and validate the raw Titanic dataset."""
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Required raw dataset not found: {data_path}")
    frame = pd.read_csv(data_path)
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Dataset contains no records.")
    if frame["Survived"].isna().any():
        raise ValueError("Survived target contains missing values.")
    if not set(frame["Survived"].dropna().unique()).issubset({0, 1}):
        raise ValueError("Survived target must contain only binary values 0 and 1.")
    return frame
