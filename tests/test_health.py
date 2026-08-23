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
    assert resp.json()["name"] == "DisasterVision AI API"
