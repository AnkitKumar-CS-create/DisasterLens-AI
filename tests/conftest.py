"""HTTP clients and optional real-model integration fixtures."""

import io
import os
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

# Albumentations otherwise attempts a network version check on import.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PRE = PROJECT_ROOT / "data" / "raw" / "train" / "images" / "hurricane-matthew_00000302_pre_disaster.png"
SAMPLE_POST = PROJECT_ROOT / "data" / "raw" / "train" / "images" / "hurricane-matthew_00000302_post_disaster.png"


@pytest.fixture
def api_settings(monkeypatch):
    from api.config import settings

    monkeypatch.setattr(settings, "api_key", "")
    monkeypatch.setattr(settings, "rate_limit_per_minute", 0)
    return settings


@pytest.fixture
def client(api_settings):
    """Use the real routes without starting the model-loading lifespan."""
    from api.main import app

    client = TestClient(app)
    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def validation_client(client, monkeypatch):
    """Let uploads reach the real validators without loading any model."""
    from api.dependencies import get_pipeline

    monkeypatch.setitem(client.app.dependency_overrides, get_pipeline, object)
    return client


@pytest.fixture
def missing_model_client(api_settings, monkeypatch, tmp_path):
    """Run the real startup path with two intentionally absent checkpoints."""
    from api.main import lifespan
    from api.routes import health, inference

    monkeypatch.setattr(api_settings, "stage1_checkpoint", tmp_path / "stage1.pt")
    monkeypatch.setattr(api_settings, "stage2_checkpoint", tmp_path / "stage2.pt")
    app = FastAPI(lifespan=lifespan)
    app.include_router(health.router)
    app.include_router(inference.router, prefix="/api/v1")
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def real_model_client():
    """Load trained checkpoints once for tests that need real inference."""
    from api.config import settings
    from api.main import app

    for stage, path in ((1, settings.stage1_checkpoint), (2, settings.stage2_checkpoint)):
        if not path.is_file():
            pytest.skip(f"Stage {stage} checkpoint unavailable at {path}")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(settings, "api_key", "")
        patch.setattr(settings, "rate_limit_per_minute", 0)
        with TestClient(app) as test_client:
            assert app.state.pipeline is not None, "Configured checkpoints failed to load"
            yield test_client


@pytest.fixture(scope="session")
def png_bytes():
    def encode(size=(16, 16)):
        with io.BytesIO() as buffer:
            Image.new("RGB", size).save(buffer, format="PNG")
            return buffer.getvalue()

    return encode


@pytest.fixture(scope="session")
def real_image_bytes() -> tuple[bytes, bytes]:
    if not SAMPLE_PRE.is_file() or not SAMPLE_POST.is_file():
        pytest.skip("Sample xBD image pair unavailable under data/raw/")
    return SAMPLE_PRE.read_bytes(), SAMPLE_POST.read_bytes()


@pytest.fixture(scope="session")
def real_predict_response(real_model_client, real_image_bytes) -> dict:
    """One real end-to-end inference call, reused read-only by every test
    that needs a real PredictResponse body (avoids re-running inference
    - which takes real GPU/MPS time - once per test)."""
    pre_bytes, post_bytes = real_image_bytes
    resp = real_model_client.post(
        "/api/v1/predict",
        files={
            "pre_image": ("pre.png", pre_bytes, "image/png"),
            "post_image": ("post.png", post_bytes, "image/png"),
        },
    )
    assert resp.status_code == 200, resp.text
    return resp.json()
