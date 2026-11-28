"""Liveness/readiness endpoint."""

from fastapi import APIRouter, Request

from api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        return HealthResponse(
            status="not_ready",
            reason=getattr(request.app.state, "model_status_reason", None),
        )
    return HealthResponse(
        status="ok",
        device=str(pipeline.device),
        stage1_epoch=pipeline.stage1_ckpt_info["epoch"],
        stage2_epoch=pipeline.stage2_ckpt_info["epoch"],
    )


@router.get("/livez", include_in_schema=False)
async def live():
    return {"status": "ok"}


@router.get("/readyz")
def ready(request: Request):
    from fastapi.responses import JSONResponse
    from sqlalchemy import select
    from sqlalchemy.exc import SQLAlchemyError

    from api.config import settings
    from api.database import Analysis, open_session

    reasons = []
    if getattr(request.app.state, "pipeline", None) is None:
        reasons.append("models_unavailable")
    if settings.database_url:
        try:
            with open_session() as session:
                session.execute(select(Analysis.id).limit(0))
        except SQLAlchemyError:
            reasons.append("history_unavailable")
    if reasons:
        return JSONResponse({"status": "not_ready", "reasons": reasons}, status_code=503)
    return {"status": "ok", "reasons": []}
