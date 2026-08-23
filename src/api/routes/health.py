"""Liveness/readiness endpoint."""

from fastapi import APIRouter, Request

from api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        return HealthResponse(status="not_ready")
    return HealthResponse(
        status="ok",
        device=str(pipeline.device),
        stage1_epoch=pipeline.stage1_ckpt_info["epoch"],
        stage2_epoch=pipeline.stage2_ckpt_info["epoch"],
    )
