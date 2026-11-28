"""PDF report generation (api/report.py) - both the pure generation
function against a real PredictResponse, and the POST /api/v1/report
endpoint end to end."""

import pytest

from api.report import MAX_PRIORITY_TABLE_ROWS, ReportGenerationError, _rank_buildings_by_priority, generate_report_pdf
from api.schemas import PredictResponse


def test_generate_report_pdf_from_real_response(real_predict_response):
    data = PredictResponse(**real_predict_response)

    pdf_bytes = generate_report_pdf(data)

    assert pdf_bytes.startswith(b"%PDF")
    assert b"%%EOF" in pdf_bytes
    assert len(pdf_bytes) > 10_000  # a real multi-image report is never this small


def test_generate_report_pdf_rejects_malformed_image_b64(real_predict_response):
    data = PredictResponse(**real_predict_response)
    data.visualizations.original_pre = "not valid base64 image data"

    with pytest.raises(ReportGenerationError):
        generate_report_pdf(data)


def test_report_endpoint_returns_pdf(real_model_client, real_predict_response):
    resp = real_model_client.post("/api/v1/report", json=real_predict_response)

    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.content.startswith(b"%PDF")


def test_report_endpoint_rejects_malformed_body(client):
    resp = client.post("/api/v1/report", json={"not": "a valid PredictResponse"})
    assert resp.status_code == 422


# ---------- Sprint 16: Triage Overview / Building Priority Summary / Affected Zones ----------


def test_rank_buildings_by_priority_is_sorted_descending_and_truncated(real_predict_response):
    buildings = PredictResponse(**real_predict_response).building_assessment.buildings
    assert len(buildings) > 3  # the real sample tile has well over 3 buildings

    ranked = _rank_buildings_by_priority(buildings, max_rows=3)

    assert len(ranked) == 3
    scores = [b.priority_score for b in ranked]
    assert scores == sorted(scores, reverse=True)
    # Must be the actual top 3 by score, not merely 3 sorted buildings.
    expected_top3_ids = {b.building_id for b in sorted(buildings, key=lambda b: b.priority_score, reverse=True)[:3]}
    assert {b.building_id for b in ranked} == expected_top3_ids


def test_rank_buildings_by_priority_returns_everything_under_max_rows(real_predict_response):
    buildings = PredictResponse(**real_predict_response).building_assessment.buildings

    ranked = _rank_buildings_by_priority(buildings, max_rows=len(buildings) + 100)

    assert len(ranked) == len(buildings)


def test_priority_table_default_max_rows_matches_module_constant(real_predict_response):
    buildings = PredictResponse(**real_predict_response).building_assessment.buildings
    assert len(buildings) > MAX_PRIORITY_TABLE_ROWS  # the real sample tile has 251 buildings

    ranked = _rank_buildings_by_priority(buildings)

    assert len(ranked) == MAX_PRIORITY_TABLE_ROWS


def test_generate_report_pdf_degrades_when_building_assessment_unavailable(real_predict_response):
    data = PredictResponse(**real_predict_response)
    data.building_assessment.available = False
    data.building_assessment.message = "Building extraction failed for this pair."
    data.building_assessment.buildings = []

    pdf_bytes = generate_report_pdf(data)

    assert pdf_bytes.startswith(b"%PDF")
    assert b"%%EOF" in pdf_bytes


def test_generate_report_pdf_degrades_when_zone_assessment_unavailable(real_predict_response):
    data = PredictResponse(**real_predict_response)
    data.zone_assessment.available = False
    data.zone_assessment.message = "Spatial clustering failed for this pair."
    data.zone_assessment.zones = []

    pdf_bytes = generate_report_pdf(data)

    assert pdf_bytes.startswith(b"%PDF")
    assert b"%%EOF" in pdf_bytes


def test_generate_report_pdf_handles_zero_buildings_without_crashing(real_predict_response):
    # available=True with an empty list is the legitimate "nothing detected"
    # case (see BuildingAssessment docs) - distinct from available=False,
    # and must not divide-by-zero on the mean-confidence calculation.
    data = PredictResponse(**real_predict_response)
    data.building_assessment.buildings = []
    data.building_assessment.building_count = 0
    data.building_assessment.review_required_count = 0

    pdf_bytes = generate_report_pdf(data)

    assert pdf_bytes.startswith(b"%PDF")
    assert b"%%EOF" in pdf_bytes


def test_generate_report_pdf_handles_zero_zones_without_crashing(real_predict_response):
    data = PredictResponse(**real_predict_response)
    data.zone_assessment.zones = []
    data.zone_assessment.zone_count = 0

    pdf_bytes = generate_report_pdf(data)

    assert pdf_bytes.startswith(b"%PDF")
    assert b"%%EOF" in pdf_bytes
