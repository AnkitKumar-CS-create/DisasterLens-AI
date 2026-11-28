# Engineering reference

## How a request becomes a saved analysis

1. `frontend/static/js/app.js` builds multipart form data and submits the
   pair to `POST /api/v1/analyses` when history is configured.
2. `src/api/routes/analyses.py` checks configuration, the optional shared
   key, and form constraints. `predict_pair` in `routes/inference.py`
   bounds upload reads and uses an AnyIO capacity limiter to pass one
   inference at a time to a thread. This allows the server to answer health
   checks during model execution.
3. `src/api/service.py` checks image format and pixel count before conversion.
   It calls the pipeline, validates the outputs, and computes overlays,
   severity, confidence, review flags and zones.
4. `save_analysis` writes the result and its image artifacts in one database
   transaction. A failed write rolls back the snapshot. A 201 response
   includes the ID and Location of the saved resource.
5. Detail requests reconstruct the prediction response from the snapshot.
   The report route renders a PDF from that result. Neither reruns inference.

## Important modules

| Code | Responsibility |
| --- | --- |
| `src/api/main.py` | Application lifespan, one model pipeline per worker, API registration and static files |
| `src/api/config.py` | Environment-backed paths, upload limits, access settings and PostgreSQL URL |
| `src/api/dependencies.py` | Resolves the pipeline or gives a 503 before a model-dependent route runs |
| `src/api/schemas.py` | Pydantic response types and nested contracts |
| `src/api/database.py` | SQLAlchemy mappings, session creation and stable history queries |
| `migrations/versions/0001_analysis_history.py` | Initial schema and index with an Alembic revision identifier |
| `src/inference/pipeline.py` | Shared preprocessing, forward passes, threshold/argmax and mask resizing |
| `src/inference/checkpoints.py` | Weights-only loading and SHA-256 fingerprinting |
| `src/inference/building_extraction.py` | Connected-component building estimates |
| `src/inference/uncertainty.py` | Softmax confidence, margins and review signals |
| `src/inference/clustering.py` | Pixel-distance clustering for affected zones |
| `src/api/report.py` | ReportLab layout and PDF rendering |
| `tests/conftest.py` | In-memory input fixtures, explicit missing models and optional real assets |

## Database design

`analyses` stores a UUID, UTC creation timestamp, severity label, runtime,
and versioned prediction JSONB. `analysis_artifacts` stores PNG bytes keyed
by analysis ID and artifact name. The foreign key cascades deletion. The
composite index on creation time and ID supports descending cursor pages.
The ID is a tie breaker if two timestamps match. History lists summaries
without selecting the large result or its images.

The snapshot currently serves detail images as base64 for frontend
compatibility. Data is stored as binary in PostgreSQL to avoid base64
expansion at rest. If imagery or volume grows, move large artifacts to
object storage, store checksums and keys in PostgreSQL, and serve them via
authorized links.

## Model and algorithms

Stage 1 produces a building probability per pixel. A threshold converts
that into a binary mask. Stage 2 encodes images with shared weights,
concatenates matching feature maps and predicts one of five damage classes
per pixel. Argmax picks each pixel’s class. Nearest-neighbor resizing
preserves integer class labels. Connected components group adjacent
building pixels, and DBSCAN-like clustering groups estimated buildings
using distance and neighbor density. The current all-pairs distance matrix
has quadratic growth in the number of candidates.

Temperature scaling changes the confidence distribution without changing
the predicted class when the temperature is positive. The service accepts
a calibration file only when its Stage 2 fingerprint matches. The JSON
contract includes both model hashes, and PDF output shows their prefixes.

## Failure and scaling model

The process can start while model assets are unavailable. `/livez` tests
the process, and `/readyz` tests models and the configured database schema.
History remains readable during model failure. Input formats and schemas
are validated separately from inference. HTTP 400 represents invalid
application input, 413 indicates an upload byte cap, 422 represents
framework type or shape validation, and 503 indicates a missing dependency.

There is one inference slot per process. The API waits for it within the
same HTTP request. A durable queue and job-status endpoint would be a
better fit if measured latency exceeds proxy timeouts or jobs must survive
restarts. The rate limiter is process-local. Multiple worker processes also
load multiple model copies.
