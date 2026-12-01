import logging
from fastapi import FastAPI, HTTPException, Request, Response
import pandas as pd

from app.dependencies import model_registry
from app.monitoring import RequestMetrics
from app.schemas import PassengerInput, PredictionResponse
from src.features.engineering import engineer_features


logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger("titanic-api")
app = FastAPI(title="Titanic Survival Prediction API", version="1.0")
metrics = RequestMetrics()


@app.on_event("startup")
def load_model() -> None:
    model_registry.load()
    LOGGER.info("Model loading status: %s", model_registry.model_loading_status)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loading_status": model_registry.model_loading_status,
    }


@app.get("/model-info")
def model_info() -> dict:
    return {
        "model_name": "Titanic_Survival_Classifier",
        "model_version": model_registry.model_version,
        "algorithm": "DecisionTreeClassifier",
        "training_timestamp": model_registry.training_timestamp,
        "features": [
            "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare",
            "Embarked", "FamilySize", "IsAlone", "Title",
        ],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(passenger: PassengerInput, request: Request) -> PredictionResponse:
    started = metrics.begin_request()
    try:
        if model_registry.model is None:
            raise RuntimeError(model_registry.error or "Model is not loaded")
        frame = pd.DataFrame([passenger.model_dump()])
        frame = engineer_features(frame)
        prediction = int(model_registry.model.predict(frame)[0])
        probability = float(model_registry.model.predict_proba(frame)[0, 1])
        prediction = int(probability >= model_registry.decision_threshold)
        metrics.record_success(started)
        LOGGER.info("Prediction completed; status=success")
        return PredictionResponse(
            survived=prediction,
            survival_probability=probability,
            prediction_label="Survived" if prediction == 1 else "Did not survive",
            model_version=model_registry.model_version,
        )
    except Exception as error:
        metrics.record_failure(started)
        LOGGER.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {error}") from error


@app.get("/metrics")
def prometheus_metrics() -> Response:
    text = metrics.prometheus_text(model_registry.model_version)
    return Response(content=text, media_type="text/plain")
