import joblib
from pathlib import Path


def load_pipeline(path: str | Path):
    """Load a complete serialized pipeline."""
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    return joblib.load(model_path)
