"""API configuration. All values are overridable via environment variables
so paths/thresholds don't need to be hard-coded for different deployments.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings:
    database_url: str = os.environ.get("DISASTERLENS_DATABASE_URL", "").strip()
    stage1_checkpoint: Path = Path(
        os.environ.get("TERRASHIELD_STAGE1_CKPT", str(PROJECT_ROOT / "checkpoints" / "stage1" / "best.pt"))
    )
    stage2_checkpoint: Path = Path(
        os.environ.get("TERRASHIELD_STAGE2_CKPT", str(PROJECT_ROOT / "checkpoints" / "stage2" / "best.pt"))
    )
    calibration_report: Path = Path(
        os.environ.get("TERRASHIELD_CALIBRATION_REPORT", str(PROJECT_ROOT / "docs" / "calibration_report.json"))
    )
    img_size: int = int(os.environ.get("TERRASHIELD_IMG_SIZE", "256"))
    default_building_threshold: float = float(os.environ.get("TERRASHIELD_BUILDING_THRESHOLD", "0.5"))
    max_upload_mb: float = float(os.environ.get("TERRASHIELD_MAX_UPLOAD_MB", "25"))
    max_image_pixels: int = int(os.environ.get("TERRASHIELD_MAX_IMAGE_PIXELS", "4194304"))
    rate_limit_per_minute: int = int(os.environ.get("TERRASHIELD_RATE_LIMIT_PER_MINUTE", "20"))
    api_key: str = os.environ.get("TERRASHIELD_API_KEY", "").strip()
    cors_origins: list[str] = [
        o.strip() for o in os.environ.get("TERRASHIELD_CORS_ORIGINS", "*").split(",") if o.strip()
    ]
    frontend_dir: Path = Path(os.environ.get("TERRASHIELD_FRONTEND_DIR", str(PROJECT_ROOT / "frontend")))


settings = Settings()
