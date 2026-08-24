"""TerraShield AI inference API + frontend.

Loads the trained Stage 1 (building localization) and Stage 2 (damage
classification) checkpoints once at startup and serves the two-stage
pipeline over HTTP. See src/inference/pipeline.py for the underlying ML
code, which is reused as-is - this module only adds the HTTP layer.

Also serves the static frontend (frontend/) from the same process so the
whole application starts with a single command. The frontend calls the
JSON API under /api/v1 (see frontend/static/js/config.js for the base URL,
kept separate from UI code).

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
from api.routes import health, inference, report
from inference.pipeline import TwoStageInferencePipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("terrashield.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Loading Stage 1 checkpoint: {settings.stage1_checkpoint}")
    logger.info(f"Loading Stage 2 checkpoint: {settings.stage2_checkpoint}")
    try:
        app.state.pipeline = TwoStageInferencePipeline(
            stage1_ckpt=settings.stage1_checkpoint,
            stage2_ckpt=settings.stage2_checkpoint,
            img_size=settings.img_size,
            building_threshold=settings.default_building_threshold,
            calibration_report=settings.calibration_report,
        )
        logger.info(f"Pipeline ready on device: {app.state.pipeline.device}")
    except Exception:
        # A missing/corrupt checkpoint must not crash ASGI startup and take
        # the whole process down - degrade to app.state.pipeline = None so
        # /health can report "not_ready" (see api/routes/health.py) instead.
        logger.exception("Failed to load inference pipeline - starting in not_ready state")
        app.state.pipeline = None
    yield
    app.state.pipeline = None


app = FastAPI(
    title="TerraShield AI API",
    description="Two-stage building localization + damage classification inference API.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    # No cookie/session auth in this API - the frontend's fetch() calls never
    # send credentials, so this stays False rather than pairing wildcard
    # origins with credentialed CORS for no functional benefit.
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(inference.router, prefix="/api/v1")
app.include_router(report.router, prefix="/api/v1")


@app.get("/api/v1/info", tags=["health"])
async def info():
    return {"name": "TerraShield AI API", "version": app.version, "docs": "/docs"}


if settings.frontend_dir.exists():
    app.mount(
        "/static", StaticFiles(directory=settings.frontend_dir / "static"), name="static"
    )

    @app.get("/", tags=["frontend"])
    async def frontend_index():
        return FileResponse(settings.frontend_dir / "index.html")
else:
    logger.warning(f"Frontend directory not found at {settings.frontend_dir}, serving API only")
