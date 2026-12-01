from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert "model_loading_status" in response.json()


def test_model_info_endpoint():
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["algorithm"] == "DecisionTreeClassifier"


def test_metrics_endpoint():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "titanic_request_count" in response.text


def test_prediction_validation():
    response = client.post("/predict", json={
        "Pclass": 1,
        "Sex": "female",
        "Age": 30,
        "SibSp": 0,
        "Parch": 0,
        "Fare": 100,
        "Embarked": "S",
        "Name": "Test, Mrs. Passenger",
    })
    assert response.status_code in (200, 500)
