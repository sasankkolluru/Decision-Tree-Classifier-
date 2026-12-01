from datetime import datetime, timezone
from pathlib import Path
import joblib


class ModelRegistry:
    def __init__(self) -> None:
        self.model = None
        self.model_version = "not-loaded"
        self.model_loading_status = "not_loaded"
        self.training_timestamp = "unknown"
        self.decision_threshold = 0.5
        self.error = None

    def load(self) -> None:
        model_path = Path("artifacts/models/titanic_pipeline_v1.joblib")
        if not model_path.exists():
            model_path = Path("artifacts/models/titanic_pipeline_v2.joblib")
        if not model_path.exists():
            self.model_loading_status = "failed"
            self.error = "No trained model artifact found"
            return
        try:
            self.model = joblib.load(model_path)
            self.model_loading_status = "loaded"
            self.model_version = "v2" if "v2" in model_path.name else "v1"
            metadata_path = Path("artifacts/metadata") / f"preprocessing_{self.model_version}.json"
            if metadata_path.exists():
                import json
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                self.training_timestamp = metadata.get(
                    "training_timestamp", datetime.now(timezone.utc).isoformat()
                )
                self.decision_threshold = float(metadata.get("decision_threshold", 0.5))
        except Exception as error:
            self.model_loading_status = "failed"
            self.error = str(error)


model_registry = ModelRegistry()
