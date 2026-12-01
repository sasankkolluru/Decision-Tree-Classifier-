from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier


def build_training_pipeline(
    preprocessor,
    selector,
    parameters: dict,
    random_state: int,
) -> Pipeline:
    """Build complete preprocessing, selection, and classifier pipeline."""
    classifier = DecisionTreeClassifier(random_state=random_state, **parameters)
    return Pipeline([
        ("preprocessor", preprocessor),
        ("feature_selection", selector),
        ("classifier", classifier),
    ])
