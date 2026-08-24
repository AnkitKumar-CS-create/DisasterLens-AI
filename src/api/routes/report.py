"""PDF assessment report endpoint.

Accepts the exact PredictResponse JSON the frontend already holds after a
successful /api/v1/predict call - no new inference, no filesystem access,
no server-side result cache. FastAPI validates the request body against
the PredictResponse schema automatically (422 on malformed data) before
this handler ever runs.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, Response

from api.auth import enforce_api_key
from api.rate_limit import enforce_rate_limit
from api.report import ReportGenerationError, generate_report_pdf
from api.schemas import PredictResponse

logger = logging.getLogger("terrashield.api")

router = APIRouter(tags=["report"])


@router.post("/report", dependencies=[Depends(enforce_api_key), Depends(enforce_rate_limit)])
async def generate_report(data: PredictResponse) -> Response:
    try:
        pdf_bytes = generate_report_pdf(data)
    except ReportGenerationError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception:
        logger.exception("Report generation failed")
        raise HTTPException(status_code=500, detail="Report generation failed") from None

    filename = "terrashield-assessment-report.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
