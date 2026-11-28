# DisasterLens AI

DisasterLens AI analyzes aligned before-and-after satellite imagery for model-estimated building damage. The dashboard displays overlays, severity, review flags, and affected zones. With PostgreSQL configured, completed analyses can be reopened and exported as PDFs.

![DisasterLens AI dashboard with analysis history and the model-unavailable status](docs/screenshots/dashboard.png)

The screenshot shows the dashboard with an empty database and missing checkpoints. [Mobile view](docs/screenshots/dashboard-mobile.png) Production inference requires a compatible, authorized Stage 1 and Stage 2 pair. The repository includes testing fixtures for software verification only.

## Architecture

```mermaid
flowchart LR
    Browser["HTML, CSS and JavaScript"] --> API["FastAPI"]
    API --> Inference["Bounded inference thread"]
    Inference --> Localize["Stage 1 U-Net"]
    Inference --> Damage["Stage 2 Siamese U-Net"]
    Localize --> Summary["Overlays and damage summaries"]
    Damage --> Summary
    Summary --> API
    API --> DB[("PostgreSQL history and artifacts")]
    API --> PDF["ReportLab PDF"]
    Migration["Alembic migrations"] --> DB
```

The stack includes Python 3.12, FastAPI, PyTorch, Pillow, OpenCV, SQLAlchemy, PostgreSQL 15, Alembic, ReportLab, pytest, Docker Compose, and GitHub Actions.

## Run locally

Use **Python 3.12**, which Docker and CI target. The local suite also ran on macOS ARM64 with Python 3.14.0. That result covers the tested local environment.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
NO_ALBUMENTATIONS_UPDATE=1 .venv/bin/uvicorn api.main:app --app-dir src
```

Open `http://127.0.0.1:8000` for the dashboard or `/docs` for the interactive API reference. With no database URL, the app provides session-only results. With no checkpoints, it serves the dashboard and existing history while inference endpoints return 503.

To use PostgreSQL locally, create an empty database, set `DISASTERLENS_DATABASE_URL` to its SQLAlchemy URL, and set a private `TERRASHIELD_API_KEY` before starting the server. Apply migrations first.

```bash
.venv/bin/alembic upgrade head
```

For the single-host Docker setup, copy `.env.example` to `.env`, replace both placeholders, then run `docker compose up --build`. See the deployment guide for readiness checks and persistent data. [Deployment guide](docs/deployment.md)

## Provision real inference

Place authorized tensor checkpoints at `checkpoints/stage1/best.pt` and `checkpoints/stage2/best.pt`, or configure alternate paths. Select before and after tiles with the same dimensions and geographic alignment. For training, calibration and validation, follow the model guide. [Training and model provisioning](docs/training.md)

## API overview

| Method and path | Purpose |
| --- | --- |
| `GET /livez` | Check whether the process responds |
| `GET /readyz` | Check model readiness and the configured history database |
| `GET /health` | Read model status for the existing dashboard |
| `POST /api/v1/analyses` | Submit a pair and store the completed result |
| `GET /api/v1/analyses` | List summaries with cursor pagination |
| `GET /api/v1/analyses/{id}` | Reopen a stored snapshot |
| `GET /api/v1/analyses/{id}/report` | Generate a PDF from that snapshot |

The legacy `POST /api/v1/predict` and `POST /api/v1/report` routes remain available. Where configured, send `X-API-Key` on data-bearing requests.

## Test

```bash
.venv/bin/python -m pytest -ra
node --check frontend/static/js/app.js
```

Unit, API, smoke, and local history tests require neither xBD nor checkpoints. Tests that need real model assets explicitly skip if an asset is unavailable. The history suite uses a temporary SQLite database by default and can target a **disposable** PostgreSQL test database through `DISASTERLENS_TEST_DATABASE_URL`. Those integration tests run migrations both up and down. [Development verification](docs/development-progress.md)

## Limitations and attribution

- Models estimate damage from aligned images. Minor and major damage are historically difficult classes. Building estimates use connected components, which can merge nearby structures. Use professional review for any safety or operational decision.
- The deployment serves one private operator or shared team scope. It has no independent user accounts or per-user isolation. Images are retained in the database until an operator manages them.
- The application code retains its original MIT license and Soyeb Mohammad’s copyright. DisasterLens AI builds on his TerraShield AI repository. Dataset and model artifacts have their own terms. [Original license](LICENSE) · [Upstream repository](https://github.com/soyebmohammad03-dev/TerraShield-AI) · [Preserved upstream documentation](docs/upstream-reference.md)

[Engineering reference](docs/engineering.md) · [Interview preparation](docs/interview-prep.md) · [Resume material](docs/resume.md)
