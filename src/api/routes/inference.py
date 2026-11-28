"""Main two-stage inference endpoint."""

import logging

from functools import partial

from anyio import CapacityLimiter, to_thread

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from api.auth import enforce_api_key
from api.config import settings
from api.dependencies import get_pipeline
from api.rate_limit import enforce_rate_limit
from api.schemas import CalibrationReport, PredictResponse
from api.service import InvalidImageError, run_inference
from inference.clustering import DEFAULT_CLUSTER_DISTANCE_PX, DEFAULT_MIN_SAMPLES
from inference.pipeline import TwoStageInferencePipeline

logger = logging.getLogger("terrashield.api")

router = APIRouter(tags=["inference"])

_inference_capacity = CapacityLimiter(1)

ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/tiff", "image/webp"}


async def _read_upload(upload: UploadFile, field_name: str) -> bytes:
    if upload.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"'{field_name}': unsupported content type {upload.content_type!r}. "
            f"Allowed: {sorted(ALLOWED_CONTENT_TYPES)}",
        )
    max_bytes = int(settings.max_upload_mb * 1024 * 1024)
    data = await upload.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"'{field_name}' exceeds max upload size of {settings.max_upload_mb}MB",
        )
    if len(data) == 0:
        raise HTTPException(status_code=400, detail=f"'{field_name}' is empty")
    return data


@router.post(
    "/predict",
    response_model=PredictResponse,
    dependencies=[Depends(enforce_api_key), Depends(enforce_rate_limit)],
)
async def predict(
    pre_image: UploadFile = File(..., description="Pre-disaster image"),
    post_image: UploadFile = File(..., description="Post-disaster image"),
    building_threshold: float = Form(
        default=settings.default_building_threshold,
        ge=0.0,
        le=1.0,
        description="Probability threshold for the binary building mask",
    ),
    cluster_distance_px: float = Form(
        default=DEFAULT_CLUSTER_DISTANCE_PX,
        ge=1.0,
        le=2000.0,
        description="Pixel-distance threshold for grouping buildings into affected zones (Sprint 4)",
    ),
    min_samples: int = Form(
        default=DEFAULT_MIN_SAMPLES,
        ge=1,
        le=50,
        description="Sprint 14: real DBSCAN minPts - minimum neighbors (counting itself) for a building to "
        "be a zone 'core' point. Default 1 preserves Sprint 4's exact single-linkage behavior (every "
        "building is core, no noise). Raising it opts into noise/outlier filtering: isolated or sparse "
        "buildings that don't meet the density requirement are excluded from every zone (zone_id null) "
        "instead of always forming their own size-1 zone.",
    ),
    pipeline: TwoStageInferencePipeline = Depends(get_pipeline),
) -> PredictResponse:
    return await predict_pair(
        pipeline, pre_image, post_image, building_threshold, cluster_distance_px, min_samples,
    )


async def predict_pair(
    pipeline: TwoStageInferencePipeline,
    pre_image: UploadFile,
    post_image: UploadFile,
    building_threshold: float,
    cluster_distance_px: float,
    min_samples: int,
) -> PredictResponse:
    pre_bytes = await _read_upload(pre_image, "pre_image")
    post_bytes = await _read_upload(post_image, "post_image")

    try:
        return await to_thread.run_sync(
            partial(run_inference, pipeline, pre_bytes, post_bytes,
                    building_threshold, cluster_distance_px, min_samples),
            limiter=_inference_capacity,
        )
    except InvalidImageError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail="Inference failed") from None


@router.get("/calibration", response_model=CalibrationReport)
async def calibration(pipeline: TwoStageInferencePipeline = Depends(get_pipeline)) -> CalibrationReport:
    """Sprint 7: the fitted temperature-scaling calibration report for the
    currently loaded Stage 2 checkpoint - not tied to any uploaded image,
    describes the model itself. 200 + available=False (not a 404) if no
    report was found at startup, matching this API's degrade-gracefully
    pattern elsewhere."""
    info = pipeline.stage2_calibration
    if not info["available"]:
        return CalibrationReport(
            available=False,
            message="No calibration report found at startup - confidence is uncalibrated "
            "(temperature=1.0). Run src/inference/calibrate_confidence.py to generate one.",
            temperature=1.0,
        )
    return CalibrationReport(available=True, **info["report"])
