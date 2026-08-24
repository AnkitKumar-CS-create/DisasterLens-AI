def test_health_reports_ready_with_real_pipeline(client):
    resp = client.get("/health")
    assert resp.status_code == 200

    body = resp.json()
    assert body["status"] == "ok"
    assert body["device"] in {"cpu", "cuda", "mps"}
    assert isinstance(body["stage1_epoch"], int)
    assert isinstance(body["stage2_epoch"], int)


def test_info_endpoint(client):
    resp = client.get("/api/v1/info")
    assert resp.status_code == 200
    assert resp.json()["name"] == "TerraShield AI API"


def test_lifespan_reports_not_ready_on_missing_checkpoint(monkeypatch, tmp_path):
    """A missing/corrupt checkpoint must not crash ASGI startup - the app
    should still come up and /health should report not_ready (the same
    branch HealthResponse already takes when app.state.pipeline is None),
    instead of the lifespan exception killing the whole process.

    Uses an isolated FastAPI app (not api.main.app) so this never touches
    the session-scoped `client` fixture's already-loaded real pipeline.
    """
    import api.config as config_module
    from fastapi import FastAPI
    from fastapi.testclient import TestClient as IsolatedTestClient

    from api.main import lifespan
    from api.routes import health as health_route

    bad_ckpt = tmp_path / "missing.pt"
    monkeypatch.setattr(config_module.settings, "stage1_checkpoint", bad_ckpt)
    monkeypatch.setattr(config_module.settings, "stage2_checkpoint", bad_ckpt)

    isolated_app = FastAPI(lifespan=lifespan)
    isolated_app.include_router(health_route.router)

    with IsolatedTestClient(isolated_app) as c:
        resp = c.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "not_ready"
