
"""FastAPI dependency providers."""

from fastapi import Request, HTTPException, status

from inference.pipeline import TwoStageInferencePipeline


def get_pipeline(request: Request) -> TwoStageInferencePipeline:
    pipeline = getattr(request.app.state, "pipeline", None)

    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI models are not loaded. Please check the model checkpoints."
        )

    return pipeline
