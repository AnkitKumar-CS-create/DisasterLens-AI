
"""DisasterLens AI inference API + frontend.

Loads the trained Stage 1 (building localization) and Stage 2 (damage
classification) checkpoints once at startup and serves the two-stage
pipeline over HTTP.

See src/inference/pipeline.py for the underlying ML code.

Also serves the static frontend (frontend/) from the same process.

Run with:
    uvicorn api.main:app --app-dir src
    (add --reload for development)
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.config import settings
from api.routes import analyses, health, inference, report
from inference.pipeline import TwoStageInferencePipeline


# Configure application logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("disasterlens.api")


# Application startup and shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info(
        f"Loading Stage 1 checkpoint: {settings.stage1_checkpoint}"
    )

    logger.info(
        f"Loading Stage 2 checkpoint: {settings.stage2_checkpoint}"
    )

    app.state.model_status_reason = None
    try:
        app.state.pipeline = TwoStageInferencePipeline(
            stage1_ckpt=settings.stage1_checkpoint,
            stage2_ckpt=settings.stage2_checkpoint,
            img_size=settings.img_size,
            building_threshold=settings.default_building_threshold,
            calibration_report=settings.calibration_report,
        )

        logger.info(
            f"Pipeline ready on device: {app.state.pipeline.device}"
        )

    except FileNotFoundError:
        logger.warning("One or more model files are missing; inference is disabled")
        app.state.pipeline = None
        app.state.model_status_reason = "checkpoint_missing"

    except Exception:
        # Allow the API to start even when model files are missing.
        # The health endpoint will report "not_ready".
        logger.exception(
            "Failed to load inference pipeline - "
            "starting in not_ready state"
        )

        app.state.pipeline = None
        app.state.model_status_reason = "model_load_failed"

    yield

    # Release the pipeline during shutdown
    app.state.pipeline = None


# Create FastAPI application
app = FastAPI(
    title="DisasterLens AI API",
    description=(
        "AI-powered satellite disaster damage assessment platform "
        "using two-stage building localization and damage classification."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


# Configure Cross-Origin Resource Sharing
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Register API routes
app.include_router(health.router)

app.include_router(
    inference.router,
    prefix="/api/v1",
)

app.include_router(
    report.router,
    prefix="/api/v1",
)


app.include_router(analyses.router, prefix="/api/v1")


# Application information endpoint
@app.get("/api/v1/info", tags=["health"])
async def info():
    return {
        "name": "DisasterLens AI API",
        "version": app.version,
        "docs": "/docs",
        "history_enabled": bool(settings.database_url),
    }


# Serve frontend application
if settings.frontend_dir.exists():

    app.mount(
        "/static",
        StaticFiles(
            directory=settings.frontend_dir / "static"
        ),
        name="static",
    )

    @app.get("/", tags=["frontend"])
    async def frontend_index():
        return FileResponse(
            settings.frontend_dir / "index.html"
        )

else:
    logger.warning(
        f"Frontend directory not found at "
        f"{settings.frontend_dir}, serving API only"
    )
