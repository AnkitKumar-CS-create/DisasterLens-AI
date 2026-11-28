"""Exercise public history routes with synthetic arrays and a migrated database."""

import os
from uuid import uuid4

import numpy as np
import pytest
from alembic import command
from alembic.config import Config

from api.database import get_engine
from api.dependencies import get_pipeline


class DeterministicPipeline:
    device = "cpu"
    stage1_ckpt_info = {"path": "test-stage1", "epoch": 0}
    stage2_ckpt_info = {"path": "test-stage2", "epoch": 0}
    stage2_calibration = {"available": False, "temperature": 1.0}

    def predict(self, pre, post, building_threshold):
        height, width = pre.shape[:2]
        return {
            "building_mask": np.zeros((height, width), dtype=np.uint8),
            "damage_mask": np.zeros((height, width), dtype=np.uint8),
            "building_prob_256": np.zeros((8, 8), dtype=np.float32),
            "damage_logits_256": np.zeros((5, 8, 8), dtype=np.float32),
            "orig_size": (height, width),
        }


@pytest.fixture
def history_client(client, api_settings, monkeypatch, tmp_path):
    # This URL, when provided, must point at a disposable test database.
    url = os.getenv("DISASTERLENS_TEST_DATABASE_URL") or f"sqlite:///{tmp_path / 'history.db'}"
    monkeypatch.setattr(api_settings, "database_url", url)
    config = Config("alembic.ini")
    command.upgrade(config, "head")
    monkeypatch.setitem(client.app.dependency_overrides, get_pipeline, DeterministicPipeline)
    try:
        yield client
    finally:
        command.downgrade(config, "base")


def upload(client, pre, post):
    return client.post("/api/v1/analyses", files={
        "pre_image": ("pre.png", pre, "image/png"),
        "post_image": ("post.png", post, "image/png"),
    })


def test_history_lifecycle_pagination_and_pdf(history_client, png_bytes, api_settings):
    assert history_client.get("/api/v1/analyses").json() == {"items": [], "next_cursor": None}
    image = png_bytes()
    first = upload(history_client, image, image)
    second = upload(history_client, image, image)
    assert first.status_code == second.status_code == 201
    assert second.headers["location"] == f'/api/v1/analyses/{second.json()["id"]}'

    page = history_client.get("/api/v1/analyses?limit=1").json()
    assert [item["id"] for item in page["items"]] == [second.json()["id"]]
    assert page["next_cursor"] == second.json()["id"]
    next_page = history_client.get("/api/v1/analyses", params={"limit": 1, "cursor": page["next_cursor"]}).json()
    assert [item["id"] for item in next_page["items"]] == [first.json()["id"]]
    assert next_page["next_cursor"] is None

    # Force fresh connections as a server process restart would.
    get_engine(api_settings.database_url).dispose()
    detail = history_client.get(first.headers["location"])
    assert detail.status_code == 200
    assert detail.json() == first.json()
    pdf = history_client.get(first.headers["location"] + "/report")
    assert pdf.status_code == 200
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.content.startswith(b"%PDF-")


def test_history_validation_and_auth(history_client, api_settings, monkeypatch, png_bytes):
    assert history_client.get("/api/v1/analyses?limit=0").status_code == 422
    assert history_client.get("/api/v1/analyses?cursor=x").status_code == 422
    assert history_client.get(f"/api/v1/analyses?cursor={uuid4()}").status_code == 400
    assert history_client.get(f"/api/v1/analyses/{uuid4()}").status_code == 404
    assert upload(history_client, png_bytes(), png_bytes((32, 32))).status_code == 400
    assert history_client.get("/api/v1/analyses").json()["items"] == []
    monkeypatch.setattr(api_settings, "api_key", "private-history")
    assert history_client.get("/api/v1/analyses").status_code == 401
    assert history_client.get("/api/v1/analyses", headers={"X-API-Key": "private-history"}).status_code == 200


def test_history_without_persistence(client, api_settings, monkeypatch):
    monkeypatch.setattr(api_settings, "database_url", "")
    assert client.get("/api/v1/info").json()["history_enabled"] is False
    assert client.get("/api/v1/analyses").status_code == 503


def test_artifact_failure_rolls_back_entire_analysis(history_client, api_settings, png_bytes):
    from sqlalchemy import event, func, select
    from sqlalchemy.exc import OperationalError

    from api.database import AnalysisArtifact, open_session

    def reject_artifact(connection, cursor, statement, parameters, context, executemany):
        if statement.startswith("INSERT INTO analysis_artifacts"):
            raise OperationalError(statement, None, RuntimeError("Test artifact write failed"))

    engine = get_engine(api_settings.database_url)
    event.listen(engine, "before_cursor_execute", reject_artifact)
    try:
        image = png_bytes()
        assert upload(history_client, image, image).status_code == 503
    finally:
        event.remove(engine, "before_cursor_execute", reject_artifact)

    assert history_client.get("/api/v1/analyses").json()["items"] == []
    with open_session() as session:
        assert session.scalar(select(func.count()).select_from(AnalysisArtifact)) == 0
