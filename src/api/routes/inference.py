"""Main two-stage inference endpoint."""

import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from api.config import settings
from api.dependencies import get_pipeline
from api.schemas import PredictResponse
from api.service import InvalidImageError, run_inference
from inference.pipeline import TwoStageInferencePipeline

logger = logging.getLogger("disastervision.api")

router = APIRouter(tags=["inference"])

ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/tiff", "image/webp"}


async def _read_upload(upload: UploadFile, field_name: str) -> bytes:
    if upload.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"'{field_name}': unsupported content type {upload.content_type!r}. "
            f"Allowed: {sorted(ALLOWED_CONTENT_TYPES)}",
        )
    data = await upload.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"'{field_name}' exceeds max upload size of {settings.max_upload_mb}MB",
        )
    if len(data) == 0:
        raise HTTPException(status_code=400, detail=f"'{field_name}' is empty")
    return data


@router.post("/predict", response_model=PredictResponse)
async def predict(
    pre_image: UploadFile = File(..., description="Pre-disaster image"),
    post_image: UploadFile = File(..., description="Post-disaster image"),
    building_threshold: float = Form(
        default=settings.default_building_threshold,
        ge=0.0,
        le=1.0,
        description="Probability threshold for the binary building mask",
    ),
    pipeline: TwoStageInferencePipeline = Depends(get_pipeline),
) -> PredictResponse:
    pre_bytes = await _read_upload(pre_image, "pre_image")
    post_bytes = await _read_upload(post_image, "post_image")

    try:
        return run_inference(pipeline, pre_bytes, post_bytes, building_threshold)
    except InvalidImageError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail="Inference failed") from None
