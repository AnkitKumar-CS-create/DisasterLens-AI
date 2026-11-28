
from fastapi.testclient import TestClient
from api.main import app


def test_homepage():
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] in {"ok", "not_ready"}


def test_api_info():
    with TestClient(app) as client:
        response = client.get("/api/v1/info")
        assert response.status_code == 200


def test_model_readiness_notice():
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert 'id="modelNotice"' in response.text
