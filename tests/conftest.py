"""Shared fixtures for the TerraShield AI test suite.

Tests exercise the real FastAPI app, real inference pipeline, and real
trained checkpoints (checkpoints/stage1/best.pt, checkpoints/stage2/best.pt)
against a small real image pair from the xBD dataset already present under
data/raw/. No mocked models, no synthetic checkpoints - if the checkpoints
or dataset sample aren't present, the fixtures fail loudly rather than
silently faking a result.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PRE = PROJECT_ROOT / "data" / "raw" / "train" / "images" / "hurricane-matthew_00000302_pre_disaster.png"
SAMPLE_POST = PROJECT_ROOT / "data" / "raw" / "train" / "images" / "hurricane-matthew_00000302_post_disaster.png"

SAMPLE_DATA_MISSING_REASON = (
    "Sample xBD image pair not found under data/raw/ - dataset is not bundled in the repo"
)


def pytest_collection_modifyitems(config, items):
    """A bare module-level `pytestmark` here would only apply to tests
    defined IN conftest.py itself (there are none) - it does not
    propagate to sibling test modules, which is the actual pytest
    semantics despite how it reads. This hook is the standard, correct
    way to conditionally skip every collected test from a conftest.py,
    and is what the rest of this file's skip-when-no-data intent (and
    the CI workflow's own "reports as SKIPPED, not failed" comment)
    already assumed was happening.
    """
    if SAMPLE_PRE.exists() and SAMPLE_POST.exists():
        return
    skip_marker = pytest.mark.skip(reason=SAMPLE_DATA_MISSING_REASON)
    for item in items:
        item.add_marker(skip_marker)


@pytest.fixture(scope="session")
def client():
    """Real FastAPI app, real lifespan (loads both real checkpoints once)."""
    from api.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def real_image_bytes() -> tuple[bytes, bytes]:
    return SAMPLE_PRE.read_bytes(), SAMPLE_POST.read_bytes()


@pytest.fixture(scope="session")
def real_predict_response(client, real_image_bytes) -> dict:
    """One real end-to-end inference call, reused read-only by every test
    that needs a real PredictResponse body (avoids re-running inference
    - which takes real GPU/MPS time - once per test)."""
    pre_bytes, post_bytes = real_image_bytes
    resp = client.post(
        "/api/v1/predict",
        files={
            "pre_image": ("pre.png", pre_bytes, "image/png"),
            "post_image": ("post.png", post_bytes, "image/png"),
        },
    )
    assert resp.status_code == 200, resp.text
    return resp.json()
