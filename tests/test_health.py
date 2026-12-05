from fastapi.testclient import TestClient

from nexus_ai.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/api/v1/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["application"] == "NEXUS AI"
    assert data["version"] == "0.1.0"


def test_root():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"