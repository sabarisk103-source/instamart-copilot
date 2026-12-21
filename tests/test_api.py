from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ask_policy_empty_question():
    response = client.post("/ask-policy", json={"question": "   "})
    assert response.status_code == 400