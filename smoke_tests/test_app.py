import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture
def client():
    client = TestClient(app)
    try:
        yield client
    finally:
        client.close()


def test_homepage(client):
    response = client.get("/")
    assert response.status_code == 200


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] in {"ok", "not_ready"}


def test_api_info(client):
    response = client.get("/api/v1/info")
    assert response.status_code == 200
    assert response.json()["name"] == "DisasterLens AI API"


def test_model_readiness_notice(client):
    response = client.get("/")
    assert response.status_code == 200
    assert 'id="modelNotice"' in response.text
