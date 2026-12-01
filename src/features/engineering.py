import re
import pandas as pd


def extract_title(name: str) -> str:
    match = re.search(r"([A-Za-z]+)\.", str(name))
    if not match:
        return "Rare"
    title = match.group(1)
    return title


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create FamilySize, IsAlone, and normalized Title features."""
    data = frame.copy()
    data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
    data["IsAlone"] = (data["FamilySize"] == 1).astype(int)
    data["Title"] = data["Name"].apply(extract_title)
    title_map = {
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs",
    }
    data["Title"] = data["Title"].replace(title_map)
    rare = {"Lady", "Countess", "Capt", "Col", "Don", "Dr", "Major",
            "Rev", "Sir", "Jonkheer", "Dona"}
    data["Title"] = data["Title"].where(~data["Title"].isin(rare), "Rare")
    data["AgeBand"] = pd.cut(
        data["Age"],
        bins=[-1, 12, 18, 35, 60, 120],
        labels=["child", "teen", "young", "adult", "senior"],
    )
    data["FareBand"] = pd.cut(
        data["Fare"],
        bins=[-1, 7.91, 14.454, 31, 1000],
        labels=["low", "mid_low", "mid_high", "high"],
    )
    data["SexPclass"] = data["Sex"].astype(str) + "_" + data["Pclass"].astype(str)
    return data
