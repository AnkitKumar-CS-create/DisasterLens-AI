"""PDF report generation (api/report.py) - both the pure generation
function against a real PredictResponse, and the POST /api/v1/report
endpoint end to end."""

import pytest

from api.report import ReportGenerationError, generate_report_pdf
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


def test_report_endpoint_returns_pdf(client, real_predict_response):
    resp = client.post("/api/v1/report", json=real_predict_response)

    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.content.startswith(b"%PDF")


def test_report_endpoint_rejects_malformed_body(client):
    resp = client.post("/api/v1/report", json={"not": "a valid PredictResponse"})
    assert resp.status_code == 422
