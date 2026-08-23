"""FastAPI dependency providers."""

from fastapi import Request

from inference.pipeline import TwoStageInferencePipeline


def get_pipeline(request: Request) -> TwoStageInferencePipeline:
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise RuntimeError("Inference pipeline is not initialized")
    return pipeline
