"""API contract tests and real-checkpoint inference integration tests."""

import base64

import pytest


def test_predict_real_images_returns_full_response(real_predict_response):
    body = real_predict_response

    assert 0.0 <= body["building"]["pixel_fraction"] <= 1.0
    assert 0.0 <= body["building"]["mean_probability"] <= 1.0
    assert body["building"]["threshold"] == 0.5

    per_class = body["damage"]["per_class"]
    assert len(per_class) == 5
    assert {c["class_name"] for c in per_class} == {
        "background",
        "no-damage",
        "minor-damage",
        "major-damage",
        "destroyed",
    }
    total_pixels = body["image"]["width"] * body["image"]["height"]
    assert sum(c["pixel_count"] for c in per_class) == total_pixels

    assert body["image"]["width"] > 0 and body["image"]["height"] > 0
    assert body["inference_time_sec"] > 0

    assert body["model_info"]["stage1_epoch"] >= 0
    assert body["model_info"]["stage2_epoch"] >= 0
    assert body["model_info"]["device"] in {"cpu", "cuda", "mps"}

    # Every visualization must be real, decodable PNG bytes - not just a
    # non-empty string.
    viz = body["visualizations"]
    for key in ("original_pre", "original_post", "building_overlay", "damage_overlay", "combined_overlay"):
        raw = base64.b64decode(viz[key])
        img = Image.open(io.BytesIO(raw))
        assert img.format == "PNG"

    # change_analysis and severity are resilient/optional fields but must
    # always be present and internally consistent.
    change = body["change_analysis"]
    assert change["overall_change_level"] in {"NONE", "LOW", "MODERATE", "HIGH"}
    if change["available"]:
        assert change["detected_building_pixels"] > 0

    severity = body["severity"]
    assert severity["severity_label"] in {"LOW", "MODERATE", "HIGH", "CRITICAL", "N/A"}
    if severity["available"]:
        assert severity["severity_score"] is not None
        assert 0.0 <= severity["severity_score"] <= 100.0


def test_predict_response_includes_change_regions(real_predict_response):
    """Sprint 1: change_analysis.regions and visualizations.change_regions_overlay,
    from a real inference call (reuses the session fixture, no extra real
    inference run)."""
    body = real_predict_response
    regions = body["change_analysis"]["regions"]
    assert isinstance(regions, list)

    prev_area = None
    for region in regions:
        assert set(region.keys()) >= {
            "region_id",
            "bbox",
            "area",
            "class_pixel_counts",
            "dominant_class",
            "status",
            "affected_fraction",
            "change_level",
            "severity_score",
        }
        assert len(region["bbox"]) == 4
        assert region["area"] > 0
        assert region["status"] in {"unchanged", "affected", "unclassified"}
        assert region["change_level"] in {"LOW", "MODERATE", "HIGH"}
        assert 0.0 <= region["affected_fraction"] <= 1.0
        if region["severity_score"] is not None:
            assert 0.0 <= region["severity_score"] <= 100.0
        if prev_area is not None:
            assert region["area"] <= prev_area  # sorted by area descending
        prev_area = region["area"]

    change_regions_overlay = body["visualizations"].get("change_regions_overlay")
    if change_regions_overlay:
        raw = base64.b64decode(change_regions_overlay)
        img = Image.open(io.BytesIO(raw))
        assert img.format == "PNG"


def test_predict_response_includes_building_assessment(real_predict_response):
    """Sprint 2: building_assessment, from a real inference call (reuses
    the session fixture, no extra real inference run). Cross-checks every
    building's region_id against the real change_analysis.regions list to
    verify the building-to-region association actually holds on real
    model output, not just synthetic fixtures."""
    body = real_predict_response
    ba = body["building_assessment"]

    assert ba["available"] is True
    assert isinstance(ba["buildings"], list)
    assert ba["building_count"] == len(ba["buildings"])

    valid_region_ids = {r["region_id"] for r in body["change_analysis"]["regions"]}

    prev_area = None
    for b in ba["buildings"]:
        assert set(b.keys()) >= {
            "building_id",
            "region_id",
            "bbox",
            "area",
            "class_pixel_counts",
            "damage_class",
            "status",
            "affected_fraction",
            "change_level",
            "severity_score",
        }
        assert len(b["bbox"]) == 4
        assert len(b["centroid"]) == 2
        x, y, w, h = b["bbox"]
        assert b["centroid"] == pytest.approx([x + w / 2.0, y + h / 2.0])
        assert b["area"] > 0
        assert b["status"] in {"unchanged", "affected", "unclassified"}
        assert b["change_level"] in {"LOW", "MODERATE", "HIGH"}
        assert 0.0 <= b["affected_fraction"] <= 1.0
        if b["severity_score"] is not None:
            assert 0.0 <= b["severity_score"] <= 100.0
        # Every building must reference a real region from this same response.
        assert b["region_id"] in valid_region_ids
        if prev_area is not None:
            assert b["area"] <= prev_area  # sorted by area descending
        prev_area = b["area"]


def test_predict_response_includes_confidence_and_review(real_predict_response):
    """Sprint 3: confidence/uncertainty/review fields on every building,
    from a real inference call (reuses the session fixture, no extra real
    inference run). Verifies real values are internally consistent with
    BuildingAssessment's own echoed thresholds - not synthetic fixtures."""
    body = real_predict_response
    ba = body["building_assessment"]

    assert set(ba["confidence_thresholds"].keys()) == {"LOW", "MEDIUM"}
    assert 0.0 < ba["confidence_thresholds"]["LOW"] < ba["confidence_thresholds"]["MEDIUM"] < 1.0
    assert 0.0 < ba["ambiguous_margin_threshold"] < 1.0
    assert set(ba["severe_damage_classes"]) <= {"minor-damage", "major-damage", "destroyed"}
    assert ba["review_required_count"] == sum(1 for b in ba["buildings"] if b["review_required"])

    # Sprint 7: calibration_temperature must be a real fitted value (only
    # 1.0, exactly, if no report was found - see calibrate_confidence.py).
    assert isinstance(ba["calibration_available"], bool)
    assert ba["calibration_temperature"] > 0.0
    if not ba["calibration_available"]:
        assert ba["calibration_temperature"] == 1.0

    low_cut = ba["confidence_thresholds"]["LOW"]
    med_cut = ba["confidence_thresholds"]["MEDIUM"]
    margin_cut = ba["ambiguous_margin_threshold"]
    severe_classes = set(ba["severe_damage_classes"])
    valid_reasons = {"low_confidence", "ambiguous_margin", "severe_damage_uncertain", "stage_disagreement"}

    for b in ba["buildings"]:
        assert 0.0 <= b["confidence"] <= 1.0
        assert 0.0 <= b["calibrated_confidence"] <= 1.0
        if not ba["calibration_available"]:
            assert b["calibrated_confidence"] == b["confidence"]
        assert b["confidence_level"] in {"LOW", "MEDIUM", "HIGH"}
        # confidence_level must match the echoed thresholds exactly.
        if b["confidence"] < low_cut:
            assert b["confidence_level"] == "LOW"
        elif b["confidence"] < med_cut:
            assert b["confidence_level"] == "MEDIUM"
        else:
            assert b["confidence_level"] == "HIGH"

        assert 0.0 <= b["mean_margin"] <= 1.0
        assert 0.0 <= b["mean_entropy"] <= 1.0
        assert b["alternative_class"] in {
            "background", "no-damage", "minor-damage", "major-damage", "destroyed",
        }
        assert isinstance(b["review_required"], bool)
        assert set(b["review_reasons"]) <= valid_reasons
        assert b["review_required"] == (len(b["review_reasons"]) > 0)

        # Cross-check each review reason actually holds, given this
        # building's own fields and the echoed thresholds - i.e. the
        # server's review logic is internally consistent, not just
        # well-typed.
        if "low_confidence" in b["review_reasons"]:
            assert b["confidence_level"] == "LOW"
        if "ambiguous_margin" in b["review_reasons"]:
            assert b["mean_margin"] < margin_cut
        if "severe_damage_uncertain" in b["review_reasons"]:
            assert b["damage_class"] in severe_classes
            assert b["confidence_level"] != "HIGH"
        if "stage_disagreement" in b["review_reasons"]:
            assert b["status"] == "unclassified"


def test_predict_response_includes_priority_and_zones(real_predict_response):
    """Sprint 4: priority_score/priority_level/priority_reasons/zone_id on
    every building, and zone_assessment.zones formed from real spatial
    data - from a real inference call (reuses the session fixture, no
    extra real inference run). Cross-checks building<->zone traceability
    in both directions on real model output."""
    body = real_predict_response
    ba = body["building_assessment"]
    za = body["zone_assessment"]

    assert za["available"] is True
    assert isinstance(za["zones"], list)
    assert za["zone_count"] == len(za["zones"])
    assert za["cluster_distance_px"] > 0
    # Sprint 13: zone-density priority bonus, echoed for transparency.
    assert za["density_bonus"] > 0
    assert 0.0 <= za["density_bonus_percentile"] <= 100.0
    # Sprint 14: DBSCAN min_samples, echoed for transparency; default
    # request here didn't set it, so it must be the backward-compatible 1.
    assert za["min_samples"] == 1

    for b in ba["buildings"]:
        assert 0.0 <= b["priority_score"] <= 100.0
        assert b["priority_level"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        assert isinstance(b["priority_reasons"], list) and len(b["priority_reasons"]) >= 1
        if b["status"] == "unclassified":
            assert b["zone_id"] is None  # excluded from clustering by design

    building_by_id = {b["building_id"]: b for b in ba["buildings"]}
    prev_affected_count = None
    for zone in za["zones"]:
        assert set(zone.keys()) >= {
            "zone_id", "building_count", "affected_building_count", "severe_building_count",
            "review_required_count", "average_severity", "average_confidence",
            "priority_score", "priority_level", "dominant_damage_class", "bbox", "centroid", "building_ids",
            "density", "dense_affected_zone",
        }
        assert zone["building_count"] == len(zone["building_ids"])
        assert zone["affected_building_count"] <= zone["building_count"]
        assert zone["severe_building_count"] <= zone["building_count"]
        assert 0.0 <= zone["average_confidence"] <= 1.0
        assert zone["priority_level"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        assert len(zone["bbox"]) == 4
        assert len(zone["centroid"]) == 2
        assert zone["density"] >= 0.0
        assert isinstance(zone["dense_affected_zone"], bool)
        if prev_affected_count is not None:
            assert zone["affected_building_count"] <= prev_affected_count  # sorted descending
        prev_affected_count = zone["affected_building_count"]

        # Every building this zone claims must exist and point back to it.
        member_statuses = set()
        for building_id in zone["building_ids"]:
            assert building_id in building_by_id
            member = building_by_id[building_id]
            assert member["zone_id"] == zone["zone_id"]
            member_statuses.add(member["status"])
            # Sprint 13: a dense zone's own bonus must be reflected on every
            # member building's priority_reasons, not just the zone dict.
            if zone["dense_affected_zone"]:
                assert "dense_affected_zone" in member["priority_reasons"]
            else:
                assert "dense_affected_zone" not in member["priority_reasons"]
        assert "affected" in member_statuses  # every kept zone has >=1 real affected building
        assert member_statuses <= {"affected", "unchanged"}  # never unclassified, by design
        # The zone's own priority_score must equal the max of its members'.
        assert zone["priority_score"] == pytest.approx(
            max(building_by_id[bid]["priority_score"] for bid in zone["building_ids"])
        )


def test_predict_min_samples_filters_noise_on_real_data(real_model_client, real_image_bytes, real_predict_response):
    """Sprint 14: real DBSCAN min_samples, exercised with a second real
    inference call (min_samples=3) against the same sample pair the
    session fixture already used with the default (min_samples=1) -
    confirms noise filtering is real, observable behavior on real model
    output, not just synthetic-data logic."""
    pre_bytes, post_bytes = real_image_bytes
    resp = real_model_client.post(
        "/api/v1/predict",
        files={"pre_image": ("pre.png", pre_bytes, "image/png"), "post_image": ("post.png", post_bytes, "image/png")},
        data={"min_samples": "3"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    za = body["zone_assessment"]

    assert za["available"] is True
    assert za["min_samples"] == 3

    default_zone_count = real_predict_response["zone_assessment"]["zone_count"]
    # Raising min_samples can only ever merge fewer/equal candidates into
    # zones than the fully-permissive default (every point core) - never more.
    assert za["zone_count"] <= default_zone_count

    candidates = [b for b in body["building_assessment"]["buildings"] if b["status"] in ("affected", "unchanged")]
    noise_buildings = [b for b in candidates if b["zone_id"] is None]
    # On this real tile, min_samples=3 does produce genuine noise points -
    # an honest, observed result, not an assumption baked into the assertion.
    assert len(noise_buildings) > 0
    for b in noise_buildings:
        assert "dense_affected_zone" not in b["priority_reasons"]  # never zoned, so never bonused


def test_predict_missing_field_returns_422(validation_client, png_bytes):
    resp = validation_client.post(
        "/api/v1/predict",
        files={"pre_image": ("pre.png", png_bytes(), "image/png")},
    )
    assert resp.status_code == 422


@pytest.mark.parametrize(
    ("filename", "content", "content_type", "message"),
    [
        ("pre.txt", b"text", "text/plain", "unsupported content type"),
        ("pre.png", b"", "image/png", "is empty"),
        ("pre.png", b"not a real png file", "image/png", "not a valid image file"),
    ],
    ids=["unsupported-content-type", "empty-file", "corrupt-image"],
)
def test_predict_rejects_invalid_upload(
    validation_client, png_bytes, filename, content, content_type, message
):
    resp = validation_client.post(
        "/api/v1/predict",
        files={
            "pre_image": (filename, content, content_type),
            "post_image": ("post.png", png_bytes(), "image/png"),
        },
    )
    assert resp.status_code == 400
    assert message in resp.json()["detail"]


def test_predict_mismatched_dimensions_returns_400(validation_client, png_bytes):
    resp = validation_client.post(
        "/api/v1/predict",
        files={
            "pre_image": ("pre.png", png_bytes(), "image/png"),
            "post_image": ("post.png", png_bytes((32, 32)), "image/png"),
        },
    )
    assert resp.status_code == 400
    assert "does not match" in resp.json()["detail"]


@pytest.mark.parametrize(
    ("setting", "limit", "status", "message"),
    [
        ("max_upload_mb", 0.00001, 413, "exceeds max upload size"),
        ("max_image_pixels", 100, 400, "exceeds the decoded image pixel limit"),
    ],
)
def test_predict_enforces_input_limits(validation_client, png_bytes, api_settings, monkeypatch,
                                      setting, limit, status, message):
    monkeypatch.setattr(api_settings, setting, limit)
    image = png_bytes()
    response = validation_client.post(
        "/api/v1/predict",
        files={
            "pre_image": ("pre.png", image, "image/png"),
            "post_image": ("post.png", image, "image/png"),
        },
    )
    assert response.status_code == status
    assert message in response.json()["detail"]


def test_predict_returns_503_without_models(missing_model_client, png_bytes):
    image = png_bytes()
    resp = missing_model_client.post(
        "/api/v1/predict",
        files={
            "pre_image": ("pre.png", image, "image/png"),
            "post_image": ("post.png", image, "image/png"),
        },
    )
    assert resp.status_code == 503
    assert resp.json() == {
        "detail": "AI models are not loaded. Please check the model checkpoints."
    }


def test_calibration_returns_503_without_models(missing_model_client):
    resp = missing_model_client.get("/api/v1/calibration")
    assert resp.status_code == 503
    assert "AI models are not loaded" in resp.json()["detail"]


def test_calibration_endpoint_against_real_pipeline(real_model_client):
    """Sprint 7: GET /api/v1/calibration - real endpoint, real pipeline
    (session-scoped `real_model_client` fixture, no new inference run). Whether or
    not docs/calibration_report.json happens to exist on this machine,
    the endpoint must respond 200 with a self-consistent, honestly-typed
    report - never fabricate values for the unavailable case."""
    resp = real_model_client.get("/api/v1/calibration")
    assert resp.status_code == 200
    body = resp.json()

    assert isinstance(body["available"], bool)
    assert body["temperature"] > 0.0

    if body["available"]:
        assert body["method"] == "temperature_scaling"
        assert body["stage2_checkpoint"] is not None
        assert body["val_split_tiles"] > 0
        assert body["val_true_building_pixels"] > 0
        assert body["ece_raw"] >= 0.0
        assert body["ece_calibrated"] >= 0.0
        for bucket_table in (body["bucket_accuracy_raw"], body["bucket_accuracy_calibrated"]):
            assert set(bucket_table.keys()) == {"0.20-0.50", "0.50-0.80", "0.80-0.95", "0.95-1.00"}
            for entry in bucket_table.values():
                assert entry["pixel_count"] >= 0
                if entry["accuracy"] is not None:
                    assert 0.0 <= entry["accuracy"] <= 1.0
        total_pixels = sum(v["pixel_count"] for v in body["bucket_accuracy_raw"].values())
        assert total_pixels == body["val_true_building_pixels"]
    else:
        assert body["temperature"] == 1.0
        assert body["message"] is not None


def test_predict_rejects_missing_api_key_when_configured(client, png_bytes, monkeypatch):
    """Sprint 12: with TERRASHIELD_API_KEY configured, an unauthenticated request
    must be rejected with 401 before it ever reaches the real pipeline -
    no real inference should run for this request."""
    import api.config as config_module

    monkeypatch.setattr(config_module.settings, "api_key", "s3cr3t-test-key")
    image = png_bytes()

    resp = client.post(
        "/api/v1/predict",
        files={
            "pre_image": ("pre.png", image, "image/png"),
            "post_image": ("post.png", image, "image/png"),
        },
    )
    assert resp.status_code == 401


def test_predict_accepts_correct_api_key_and_runs_real_inference(real_model_client, real_image_bytes, monkeypatch):
    """Sprint 12: the full auth -> rate-limit -> real inference chain
    works end to end with a correctly-supplied X-API-Key header - this is
    a genuine extra real-checkpoint inference call, not reused from the
    session fixture, specifically to prove auth doesn't break the happy
    path."""
    import api.config as config_module

    monkeypatch.setattr(config_module.settings, "api_key", "s3cr3t-test-key")
    pre_bytes, post_bytes = real_image_bytes

    resp = real_model_client.post(
        "/api/v1/predict",
        files={
            "pre_image": ("pre.png", pre_bytes, "image/png"),
            "post_image": ("post.png", post_bytes, "image/png"),
        },
        headers={"X-API-Key": "s3cr3t-test-key"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["image"]["width"] > 0


def test_liveness_remains_responsive_during_prediction(validation_client, png_bytes, monkeypatch):
    import asyncio
    from threading import Event

    from httpx import ASGITransport, AsyncClient

    from api.routes import inference

    started = Event()
    release = Event()

    def slow_inference(*args):
        started.set()
        if not release.wait(5):
            raise RuntimeError("Liveness was blocked by the inference call")
        raise inference.InvalidImageError("End of deterministic timing test")

    monkeypatch.setattr(inference, "run_inference", slow_inference)
    image = png_bytes()

    async def exercise():
        async with AsyncClient(
            transport=ASGITransport(app=validation_client.app), base_url="http://test"
        ) as client:
            request = asyncio.create_task(client.post(
                "/api/v1/predict",
                files={
                    "pre_image": ("pre.png", image, "image/png"),
                    "post_image": ("post.png", image, "image/png"),
                },
            ))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                live = await asyncio.wait_for(client.get("/livez"), timeout=2)
                assert live.status_code == 200
                assert not request.done()
            finally:
                release.set()
                response = await request
            assert response.status_code == 400

    asyncio.run(exercise())
