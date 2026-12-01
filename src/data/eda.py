from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def run_eda(frame: pd.DataFrame, figures_dir: str | Path, missing_report: str | Path) -> dict:
    """Generate EDA summaries and core Titanic visualizations."""
    figures = Path(figures_dir)
    figures.mkdir(parents=True, exist_ok=True)
    missing_report = Path(missing_report)
    missing_report.parent.mkdir(parents=True, exist_ok=True)

    missing = pd.DataFrame({
        "missing_count": frame.isna().sum(),
        "missing_percent": frame.isna().mean().mul(100),
    })
    missing.to_csv(missing_report)

    plt.figure(figsize=(8, 5))
    frame["Survived"].value_counts().sort_index().plot(kind="bar")
    plt.xticks([0, 1], ["Did not survive", "Survived"], rotation=0)
    plt.ylabel("Count")
    plt.title("Target Distribution")
    plt.tight_layout()
    plt.savefig(figures / "target_distribution.png")
    plt.close()

    sns.countplot(data=frame, x="Sex", hue="Survived")
    plt.title("Survival by Sex")
    plt.tight_layout()
    plt.savefig(figures / "survival_by_sex.png")
    plt.close()

    sns.countplot(data=frame, x="Pclass", hue="Survived")
    plt.title("Survival by Passenger Class")
    plt.tight_layout()
    plt.savefig(figures / "survival_by_pclass.png")
    plt.close()

    sns.histplot(data=frame, x="Age", hue="Survived", bins=30, kde=True)
    plt.title("Age Distribution by Survival")
    plt.tight_layout()
    plt.savefig(figures / "age_distribution.png")
    plt.close()

    sns.countplot(data=frame, x="Embarked", hue="Survived")
    plt.title("Survival by Embarkation Port")
    plt.tight_layout()
    plt.savefig(figures / "survival_by_embarked.png")
    plt.close()

    numeric = frame.select_dtypes(include="number")
    plt.figure(figsize=(10, 8))
    sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Numerical Feature Correlations")
    plt.tight_layout()
    plt.savefig(figures / "correlation_heatmap.png")
    plt.close()

    return {
        "shape": frame.shape,
        "missing_values": missing.to_dict("index"),
        "target_distribution": frame["Survived"].value_counts().sort_index().to_dict(),
        "duplicate_records": int(frame.duplicated().sum()),
    }
