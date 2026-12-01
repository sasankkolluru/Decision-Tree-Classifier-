from pathlib import Path
import json

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import tree
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)


def evaluate_model(
    model,
    x_test,
    y_test,
    version: str,
    report_dir: str | Path,
    decision_threshold: float = 0.5,
) -> dict:
    """Evaluate and save metrics and plots for a trained pipeline."""
    report_path = Path(report_dir)
    figure_dir = report_path / "figures"
    metric_dir = report_path / "metrics"
    figure_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= decision_threshold).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }

    report = classification_report(y_test, predictions, digits=4)
    (metric_dir / f"classification_report_{version}.txt").write_text(report, encoding="utf-8")
    (metric_dir / f"metrics_{version}.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    matrix = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {version}")
    plt.tight_layout()
    plt.savefig(figure_dir / f"confusion_matrix_{version}.png")
    plt.close()

    false_positive, true_positive, _ = roc_curve(y_test, probabilities)
    plt.figure(figsize=(7, 5))
    plt.plot(false_positive, true_positive, label=f"ROC (AUC={metrics['roc_auc']:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {version}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_dir / f"roc_curve_{version}.png")
    plt.close()

    classifier = model.named_steps["classifier"]
    importances = classifier.feature_importances_
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    selected = model.named_steps["feature_selection"].get_support(indices=True)
    selected_names = [feature_names[index] for index in selected]
    if len(selected_names) == len(importances):
        order = sorted(range(len(importances)), key=lambda i: importances[i], reverse=True)
        plt.figure(figsize=(9, 6))
        sns.barplot(
            x=[importances[i] for i in order],
            y=[selected_names[i] for i in order],
        )
        plt.title(f"Feature Importance - {version}")
        plt.tight_layout()
        plt.savefig(figure_dir / f"feature_importance_{version}.png")
        plt.close()

    plt.figure(figsize=(20, 10))
    tree.plot_tree(
        classifier,
        feature_names=selected_names,
        class_names=["Died", "Survived"],
        filled=True,
    )
    plt.tight_layout()
    plt.savefig(figure_dir / f"decision_tree_{version}.png")
    plt.close()
    return metrics
