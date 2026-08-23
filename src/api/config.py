"""API configuration. All values are overridable via environment variables
so paths/thresholds don't need to be hard-coded for different deployments.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings:
    stage1_checkpoint: Path = Path(
        os.environ.get("DV_STAGE1_CKPT", str(PROJECT_ROOT / "checkpoints" / "stage1" / "best.pt"))
    )
    stage2_checkpoint: Path = Path(
        os.environ.get("DV_STAGE2_CKPT", str(PROJECT_ROOT / "checkpoints" / "stage2" / "best.pt"))
    )
    img_size: int = int(os.environ.get("DV_IMG_SIZE", "256"))
    default_building_threshold: float = float(os.environ.get("DV_BUILDING_THRESHOLD", "0.5"))
    max_upload_mb: float = float(os.environ.get("DV_MAX_UPLOAD_MB", "25"))
    cors_origins: list[str] = [
        o.strip() for o in os.environ.get("DV_CORS_ORIGINS", "*").split(",") if o.strip()
    ]
    frontend_dir: Path = Path(os.environ.get("DV_FRONTEND_DIR", str(PROJECT_ROOT / "frontend")))


settings = Settings()
