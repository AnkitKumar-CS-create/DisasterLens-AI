"""Single-operator history backed by immutable completed analysis snapshots."""

import base64
import logging
from datetime import datetime, timezone
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel, field_validator
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from api.auth import enforce_api_key
from api.config import settings
from api.database import Analysis, AnalysisArtifact, list_analyses, open_session, utc_now
from api.dependencies import get_pipeline
from api.rate_limit import enforce_rate_limit
from api.report import generate_report_pdf
from api.routes.inference import predict_pair
from api.schemas import PredictResponse
from inference.clustering import DEFAULT_CLUSTER_DISTANCE_PX, DEFAULT_MIN_SAMPLES
from inference.pipeline import TwoStageInferencePipeline

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/analyses", tags=["analyses"], dependencies=[Depends(enforce_api_key)])


class DatedAnalysis(BaseModel):
    id: UUID
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def keep_utc(cls, value: datetime) -> datetime:
        # SQLite strips timezone offsets. Persisted timestamps are always UTC.
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class AnalysisSummary(DatedAnalysis):
    severity: str
    runtime: float


class HistoryPage(BaseModel):
    items: list[AnalysisSummary]
    next_cursor: UUID | None


class AnalysisDetail(DatedAnalysis):
    result: PredictResponse


def require_history():
    if not settings.database_url:
        raise HTTPException(503, detail="Analysis history is not configured")


def database_unavailable(exc: SQLAlchemyError):
    logger.error("Analysis database operation failed (%s)", type(exc).__name__)
    return HTTPException(503, detail="Analysis history is temporarily unavailable")


def save_analysis(result: PredictResponse) -> AnalysisDetail:
    snapshot = result.model_dump(mode="json", exclude={"visualizations"})
    created_at = utc_now()
    try:
        with open_session() as session, session.begin():
            row = Analysis(
                created_at=created_at,
                severity=result.severity.severity_label,
                runtime=result.inference_time_sec,
                result={"schema_version": 1, "prediction": snapshot},
            )
            session.add(row)
            session.flush()
            analysis_id = row.id
            for name, content in result.visualizations.model_dump().items():
                if content is not None:
                    session.add(AnalysisArtifact(
                        analysis_id=analysis_id, name=name, data=base64.b64decode(content, validate=True)
                    ))
    except SQLAlchemyError as exc:
        raise database_unavailable(exc) from exc
    return AnalysisDetail(id=analysis_id, created_at=created_at, result=result)


def load_analysis(analysis_id: UUID) -> AnalysisDetail:
    try:
        with open_session() as session:
            row = session.get(Analysis, analysis_id)
            if row is None:
                raise HTTPException(404, detail="Analysis not found")
            artifacts = session.scalars(
                select(AnalysisArtifact).where(AnalysisArtifact.analysis_id == analysis_id)
            )
            images = {item.name: base64.b64encode(item.data).decode("ascii") for item in artifacts}
            result = PredictResponse.model_validate({**row.result["prediction"], "visualizations": images})
            return AnalysisDetail(id=row.id, created_at=row.created_at, result=result)
    except SQLAlchemyError as exc:
        raise database_unavailable(exc) from exc


@router.post("", status_code=201, response_model=AnalysisDetail, dependencies=[
    Depends(require_history), Depends(enforce_rate_limit),
])
async def create_analysis(
    response: Response,
    pre_image: Annotated[UploadFile, File()],
    post_image: Annotated[UploadFile, File()],
    pipeline: Annotated[TwoStageInferencePipeline, Depends(get_pipeline)],
    building_threshold: Annotated[float, Form(ge=0.0, le=1.0)] = settings.default_building_threshold,
    cluster_distance_px: Annotated[float, Form(ge=1.0, le=2000.0)] = DEFAULT_CLUSTER_DISTANCE_PX,
    min_samples: Annotated[int, Form(ge=1, le=50)] = DEFAULT_MIN_SAMPLES,
):
    result = await predict_pair(
        pipeline, pre_image, post_image, building_threshold, cluster_distance_px, min_samples
    )
    detail = await run_in_threadpool(save_analysis, result)
    response.headers["Location"] = f"/api/v1/analyses/{detail.id}"
    return detail


@router.get("", response_model=HistoryPage, dependencies=[Depends(require_history)])
def history(limit: Annotated[int, Query(ge=1, le=100)] = 20, cursor: UUID | None = None):
    try:
        with open_session() as session:
            rows = list_analyses(session, limit, cursor)
            items = [AnalysisSummary(**row._mapping) for row in rows[:limit]]
            return HistoryPage(items=items, next_cursor=items[-1].id if len(rows) > limit else None)
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        raise database_unavailable(exc) from exc


@router.get("/{analysis_id}", response_model=AnalysisDetail, dependencies=[Depends(require_history)])
def detail(analysis_id: UUID):
    return load_analysis(analysis_id)


@router.get("/{analysis_id}/report", dependencies=[Depends(require_history), Depends(enforce_rate_limit)])
def report(analysis_id: UUID):
    analysis = load_analysis(analysis_id)
    try:
        pdf = generate_report_pdf(analysis.result)
    except Exception as exc:
        logger.exception("Stored report generation failed for %s", analysis_id)
        raise HTTPException(500, detail="Report generation failed") from exc
    return Response(pdf, media_type="application/pdf", headers={
        "Content-Disposition": f'attachment; filename="disasterlens-{analysis_id}.pdf"'
    })
