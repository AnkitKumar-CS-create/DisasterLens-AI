# TerraShield AI - single-process API + frontend container.
#
# Model checkpoints (checkpoints/) and the xBD dataset (data/) are
# deliberately NOT baked into this image - both are bring-your-own (see
# README "Dataset" / "Installation") and are gitignored for the same
# reason. Mount them read-only at runtime instead (see docker-compose.yml).
#
# No GPU/MPS assumed: inference/pipeline.py's get_device() already falls
# back MPS -> CUDA -> CPU at runtime, so this image runs correctly (just
# slower) on a CPU-only host with no build-time changes needed.
FROM python:3.12-slim

WORKDIR /app

# opencv-python-headless still dynamically links a small set of system
# image/X11 libraries at import time even without any GUI/display use.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY frontend/ frontend/
COPY docs/ docs/

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
