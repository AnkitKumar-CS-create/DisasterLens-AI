def test_health_reports_ready_with_real_pipeline(real_model_client):
    resp = real_model_client.get("/health")
    assert resp.status_code == 200

    body = resp.json()
    assert body["status"] == "ok"
    assert body["device"] in {"cpu", "cuda", "mps"}
    assert isinstance(body["stage1_epoch"], int)
    assert isinstance(body["stage2_epoch"], int)


def test_info_endpoint(client):
    resp = client.get("/api/v1/info")
    assert resp.status_code == 200
    assert resp.json()["name"] == "DisasterLens AI API"


def test_lifespan_reports_not_ready_on_missing_checkpoint(missing_model_client):
    resp = missing_model_client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "not_ready"
