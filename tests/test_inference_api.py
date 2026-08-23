"""POST /api/v1/predict - real inference on a real image pair, plus
malformed/invalid input handling. Uses the real trained checkpoints via
the `client` fixture's real app lifespan (see conftest.py) - no mocked
pipeline."""

import base64
import io

from PIL import Image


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


def test_predict_missing_field_returns_422(client, real_image_bytes):
    pre_bytes, _post_bytes = real_image_bytes
    resp = client.post(
        "/api/v1/predict",
        files={"pre_image": ("pre.png", pre_bytes, "image/png")},
    )
    assert resp.status_code == 422


def test_predict_unsupported_content_type_returns_400(client, real_image_bytes):
    pre_bytes, post_bytes = real_image_bytes
    resp = client.post(
        "/api/v1/predict",
        files={
            "pre_image": ("pre.txt", pre_bytes, "text/plain"),
            "post_image": ("post.png", post_bytes, "image/png"),
        },
    )
    assert resp.status_code == 400


def test_predict_empty_file_returns_400(client, real_image_bytes):
    _pre_bytes, post_bytes = real_image_bytes
    resp = client.post(
        "/api/v1/predict",
        files={
            "pre_image": ("pre.png", b"", "image/png"),
            "post_image": ("post.png", post_bytes, "image/png"),
        },
    )
    assert resp.status_code == 400


def test_predict_corrupt_image_returns_400(client, real_image_bytes):
    _pre_bytes, post_bytes = real_image_bytes
    resp = client.post(
        "/api/v1/predict",
        files={
            "pre_image": ("pre.png", b"not a real png file", "image/png"),
            "post_image": ("post.png", post_bytes, "image/png"),
        },
    )
    assert resp.status_code == 400


def test_predict_mismatched_dimensions_returns_400(client, real_image_bytes):
    pre_bytes, post_bytes = real_image_bytes

    # Re-encode post_image at a different resolution so the two uploads
    # have mismatched shapes - the same real-world condition
    # api/service.py's InvalidImageError guards against.
    post_img = Image.open(io.BytesIO(post_bytes)).convert("RGB").resize((512, 512))
    buf = io.BytesIO()
    post_img.save(buf, format="PNG")
    resized_post_bytes = buf.getvalue()

    resp = client.post(
        "/api/v1/predict",
        files={
            "pre_image": ("pre.png", pre_bytes, "image/png"),
            "post_image": ("post.png", resized_post_bytes, "image/png"),
        },
    )
    assert resp.status_code == 400
