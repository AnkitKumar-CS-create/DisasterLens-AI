# DisasterVision AI

An end-to-end research prototype for automated building damage assessment
from satellite/aerial imagery: upload a pre-disaster and post-disaster
image of the same location, and a two-stage deep learning pipeline
localizes buildings, classifies per-pixel damage severity, compares the
before/after state, derives a model-based severity score, and exports a
PDF assessment report — all from one FastAPI + vanilla-JS application.

Built as a time-boxed research prototype (dataset → model → inference →
API → frontend), documented here end to end.

**Disclaimer: Predictions are model estimates, not verified disaster
reports. The severity/risk score is model-derived and is NOT an official
structural-safety or disaster-risk rating. This is a research prototype,
not a production emergency-response tool.**

---

## Table of contents

- [Problem statement](#problem-statement)
- [Motivation](#motivation)
- [Key features](#key-features)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [The two-stage ML system](#the-two-stage-ml-system)
  - [Stage 1 — building localization](#stage-1--building-localization)
  - [Stage 2 — damage classification](#stage-2--damage-classification)
- [Before vs After Change Analysis](#before-vs-after-change-analysis)
- [Severity / Risk Assessment](#severity--risk-assessment)
- [Automatic PDF Assessment Report](#automatic-pdf-assessment-report)
- [Inference pipeline](#inference-pipeline)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Starting the application](#starting-the-application)
- [API endpoints](#api-endpoints)
- [Example workflow](#example-workflow)
- [Testing / validation results](#testing--validation-results)
- [Known limitations](#known-limitations)
- [Disclaimer](#disclaimer)
- [Future improvements](#future-improvements)

---

## Problem statement

After a disaster, humanitarian responders need a fast read on which
buildings were damaged and how severely, long before ground survey teams
can reach every site. Manually reviewing satellite imagery tile-by-tile
doesn't scale. This project prototypes an automated pipeline that takes a
before/after image pair of the same location and produces:

1. A building footprint mask (where are the buildings?)
2. A 5-class damage severity map (how badly was each building hit?)
3. A before/after change comparison and a model-derived severity score
4. A shareable PDF report summarizing all of the above

as a foundation for a real damage-assessment tool — not a replacement for
verified ground truth.

## Motivation

Ground survey after a disaster is slow, resource-limited, and inherently
sequential — teams can only physically reach a handful of sites per day.
Satellite/aerial imagery is available almost immediately, but reviewing
it manually, tile by tile, across an entire affected region does not
scale to the volume responders actually need to triage. This project
explores how far a from-scratch, two-stage deep learning pipeline
(building localization → damage classification) can get on a public
disaster-imagery benchmark (xBD/xView2) as a rapid, automatable,
first-pass triage signal — explicitly documenting where the current
models are strong and where they are weak, rather than overstating
readiness.

## Key features

- **Two-stage deep learning pipeline** — building localization followed
  by 5-class per-pixel damage classification, trained from scratch on
  real xBD imagery (not a pretrained third-party model).
- **Building localization** — binary building footprint mask from the
  pre-disaster image.
- **Damage segmentation** — per-pixel classification into background /
  no-damage / minor-damage / major-damage / destroyed from the pre/post
  pair.
- **Before vs After Change Analysis** — pixel-area statistics comparing
  unchanged vs. affected building area, derived entirely from the two
  model outputs above.
- **Severity / Risk Map** — a deterministic, transparent 0–100
  model-derived severity score and color-coded severity visualization.
- **Automatic PDF Assessment Report** — a one-click, multi-page PDF
  export summarizing every result above, generated from the same
  analysis already shown in the UI.
- **FastAPI backend + vanilla-JS frontend** — one process, one command,
  no Node build step.

## Architecture

```
 Browser (frontend/)                FastAPI (src/api/)                    ML (src/inference, src/models)
 ┌──────────────────┐   multipart   ┌──────────────────────┐   in-proc    ┌─────────────────────────┐
 │ upload pre/post   │──────────────▶│ POST /api/v1/predict │─────────────▶│ TwoStageInferencePipeline│
 │ image, threshold  │               │                      │              │  Stage 1: ResNet34 U-Net │
 │                    │◀──────────────│ JSON + base64        │◀─────────────│  Stage 2: Siamese U-Net  │
 │                    │               │ visualizations +     │              │  (loaded once at startup)│
 │                    │               │ change_analysis +    │              └─────────────────────────┘
 │                    │               │ severity              │
 │                    │               └──────────────────────┘
 │                    │   JSON        ┌──────────────────────┐
 │ render results,     │──────────────▶│ POST /api/v1/report  │  (pure presentation layer —
 │ generate report     │◀──────────────│ same JSON body back →│   no new inference; reportlab)
 └──────────────────┘   PDF          │ PDF bytes             │
                                       └──────────────────────┘
```

The frontend is static HTML/CSS/vanilla JS with no build step, served by
the same FastAPI process (`app.mount("/static", ...)` + `GET /` returns
`frontend/index.html`) — one process, one command, no Node toolchain. The
API base URL is isolated in `frontend/static/js/config.js` so the
frontend could be pointed at a different backend without code changes.
Change analysis, severity scoring, and PDF generation are all computed
from the *same* `building_mask`/`damage_mask` that `/api/v1/predict`
already produces — no second round of model inference.

## Dataset

**xBD / xView2** (`data/raw/train/`, not included in this repo — bring your
own copy from [xview2.org](https://xview2.org)): 5,598 images (2,799
pre/post-disaster tile pairs, 1024×1024) across 10 disaster events
(hurricanes, wildfires, earthquake, tsunami, volcano, flooding), with
building polygon labels and pre-rasterized 5-class damage target masks.

**Integrity audit** (`docs/data_audit_report.md`, `src/data/audit_dataset.py`):
0 missing files, 0 corrupt files, 0 unexpected label values across the
full archive.

**Train/val split** (`splits/train_val_split.csv`, `splits/SPLIT_RATIONALE.md`,
`src/data/make_split.py`): **2,341 train / 458 val tiles**, split at
**catalog/source-scene granularity** (not per-tile) — every tile traces to
one of 25 source satellite scenes, and a whole scene is assigned to either
train or val, never split. This was a deliberate fix after an earlier
per-tile-random split was found to leak: tiles from the same source scene
are geographically adjacent, so a naive random split put near-duplicate
neighboring tiles on both sides of train/val, inflating validation
metrics. See `SPLIT_RATIONALE.md` for the full investigation.

**Class imbalance** (`docs/class_weights.json`, computed from the train
split only, to avoid leaking validation statistics into loss weighting):
background dominates at ~94% of pixels; damage-class weights use inverse
square-root frequency (dampened, not raw inverse-frequency, which
destabilized early training).

## The two-stage ML system

Two independently-trained stages (`docs/model_architecture.md` has the
original design rationale).

### Stage 1 — building localization

- **Model**: `smp.Unet`, ResNet34 encoder (ImageNet-pretrained), 1-channel
  binary output (`src/models/unet.py`).
- **Input**: pre-disaster image only. **Target**: the dataset's binary
  building mask.
- **Loss**: `BCEWithLogitsLoss(pos_weight)` + Dice, where `pos_weight` is
  square-root-dampened from the raw background/building pixel ratio
  (16.58 → 4.07) — an undampened weight was found to cause severe
  over-prediction (high recall, very low precision) in an earlier run.
- **Training**: 256×256, batch 8, AdamW, 1-epoch linear warmup → cosine
  decay (peak 1e-4 → min 1e-6), photometric + geometric augmentation,
  early stopping (patience 4). Ran 12/12 epochs, best at epoch 10.
- **Result** (`checkpoints/stage1/best.pt`, val split): **Dice 0.7052,
  IoU 0.5446, precision 0.6300, recall 0.8008, pixel accuracy 0.9501.**

### Stage 2 — damage classification

- **Model**: `SiameseUNet` (`src/models/siamese_unet.py`) — one
  shared-weight ResNet34 encoder run separately on the pre- and
  post-disaster images, features concatenated channel-wise at every
  encoder stage, decoded by `UnetDecoder` into a 5-class
  (background + 4 damage severities) per-pixel map. Encoder initialized
  from Stage 1's trained weights (a directly related task), not plain
  ImageNet.
- **Loss**: weighted `CrossEntropyLoss` (train-split-only, sqrt-dampened
  class weights) + **2×** weighted `DiceLoss` — the Dice weight was
  doubled after diagnosis showed background+no-damage still claimed ~84%
  of the CE loss mass even after dampening; Dice is class-uniform, so
  upweighting it directly counters that.
- **Training**: 256×256, batch 8, AdamW (constant LR), 8 epochs.
- **Result** (`checkpoints/stage2/best.pt`, val split, epoch 8): **macro
  F1 0.4474, mean IoU 0.3531.** Per-class F1: background 0.969,
  no-damage 0.622, **minor-damage 0.128**, **major-damage 0.155**,
  destroyed 0.363. Confusion-matrix analysis showed minor/major-damage
  pixels are mostly absorbed into their *neighboring* severity classes
  (an ordinal-boundary confusion, not a missing-signal problem) — see
  the diagnosis in `runs/stage2_run2/` for the full investigation. This
  is the model's weakest area; treat minor/major-damage predictions with
  the most caution.

All metrics above are exactly what the training runs produced — see
`runs/stage1_run2/training_log.json` and `runs/stage2_run2/training_log.json`
for full per-epoch history, confusion matrices, and configs.

## Before vs After Change Analysis

`src/inference/change_analysis.py` — `compute_change_analysis()`. Pure
numpy, no new model inference: derived entirely from the existing Stage 1
`building_mask` and Stage 2 `damage_mask` already computed for
`/api/v1/predict`.

Within the Stage-1-detected building area, every pixel is bucketed as
**unchanged** (Stage 2 predicted no-damage), **affected** (minor + major +
destroyed), or **unclassified** (Stage 1 says building, Stage 2 says
background — the two heads disagreeing, reported separately rather than
silently folded into either bucket). `overall_change_level`
(NONE/LOW/MODERATE/HIGH) is an explicitly-labeled heuristic bucketing of
the affected-area fraction, not a validated severity standard. This
pipeline has no geographic resolution for uploaded images, so every
figure is a pixel count or percentage — never a physical area unit.

## Severity / Risk Assessment

`src/inference/severity.py` — `compute_severity()`. Also pure numpy/
OpenCV, also derived entirely from the existing two model outputs — no
new inference.

A deterministic 0–100 score: a weighted average over classified building
pixels only (`no-damage`: 0, `minor-damage`: 25, `major-damage`: 65,
`destroyed`: 100 — the front-loaded gap between minor and major reflects
that "major" implies significant structural harm, not a linear step up).
Pixels where Stage 1 and Stage 2 disagree are excluded from both the
numerator and denominator rather than assigned a fabricated weight. The
score maps to a label (LOW < 25, MODERATE < 50, HIGH < 75, else CRITICAL).
A `buildings_detected` count comes from naive connected-components
analysis on the building mask (`MIN_BUILDING_COMPONENT_AREA = 15px`) —
this is **not** true building-instance segmentation; touching/overlapping
buildings in dense rows will merge into one component and be undercounted.

**This is not an official disaster-risk or structural-safety rating** —
the weighting formula, thresholds, and their rationale are fully
transparent in `src/inference/severity.py` and are echoed back in every
API response (`severity.weights`, `severity.level_thresholds`) so nothing
about the score is a black box.

## Automatic PDF Assessment Report

`src/api/report.py` — `generate_report_pdf()`, built with `reportlab`
(pure-Python, no system dependencies like Cairo/Pango). Pure presentation
layer: takes the exact `PredictResponse` JSON the frontend already holds
after a successful `/api/v1/predict` call and renders it to a multi-page
PDF — no new inference, no filesystem access, no server-side result
cache. `POST /api/v1/report` accepts that JSON body directly and returns
the PDF as `application/pdf`.

The report includes: a header with generation timestamp/report ID/image
resolution/inference time, the input pre/post images, all four model
visualizations, the full damage-class breakdown table, the before/after
change-analysis summary, the severity assessment (score, label, weights,
thresholds), model/checkpoint provenance, technical statistics, and a
disclaimer page — the same disclaimer language used throughout this
README and the UI.

## Inference pipeline

`src/inference/pipeline.py` — `TwoStageInferencePipeline`:

1. Load both checkpoints once (at API startup, not per-request).
2. Preprocess pre/post images identically to validation (resize to
   256×256, ImageNet normalization) via the same `build_transform()` used
   in training (`src/data/transforms.py`), so inference matches training
   exactly.
3. Run Stage 1 on the pre-disaster image → threshold at the configurable
   probability (default 0.5) → binary mask.
4. Run Stage 2 on the pre/post pair → argmax → 5-class mask.
5. **Resize predictions back to the original input resolution** with
   **nearest-neighbor** interpolation only (never bilinear — that would
   blend discrete class indices into meaningless intermediate values).

`src/inference/visualize.py` renders the building overlay (blue tint),
damage overlay (green/yellow/orange/red by severity), and change map
(unchanged/damage-severity tint) shared by the CLI tools and the API.
`src/inference/run_inference.py` and `validate_sample_tiles.py` are small
CLI utilities for local spot-checking against real files.

## Technology stack

- **ML**: PyTorch (Apple Silicon MPS / CUDA / CPU), `segmentation-models-pytorch`
  (U-Net decoder + ResNet34 encoder), Albumentations, OpenCV, TensorBoard
  (training logs).
- **Backend**: FastAPI, Uvicorn (with `uvloop`/`httptools` accelerators),
  Pydantic schemas, `python-multipart` for file uploads.
- **PDF generation**: ReportLab (pure Python, no system dependencies).
- **Frontend**: static HTML/CSS/vanilla JavaScript — no framework, no
  build step, no Node toolchain.
- **Testing**: pytest, FastAPI's `TestClient` (httpx-backed).

## Project structure

```
src/
  data/        dataset audit, split generation, class weights, PyTorch Dataset
  models/      Stage 1 U-Net, Stage 2 Siamese U-Net
  training/    loss functions, metrics, Stage 1/2 training scripts
  inference/   TwoStageInferencePipeline, change analysis, severity, visualization, CLI tools
  api/         FastAPI app, routes, schemas, service layer, PDF report generation
frontend/      static HTML/CSS/JS UI
tests/         pytest suite (health, inference API, change analysis, severity, PDF report)
splits/        train/val split manifest + rationale
docs/          dataset audit report, class weights, architecture notes
checkpoints/   trained model weights (stage1/best.pt, stage2/best.pt)
runs/          training logs, TensorBoard events, inference validation outputs
data/          raw xBD dataset (bring your own copy)
```

## Installation

```bash
cd DisasterVision-AI
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Requires the trained checkpoints at `checkpoints/stage1/best.pt` and
`checkpoints/stage2/best.pt` (produced by `src/training/train_stage1.py`
and `train_stage2.py` — not included in this repo; see `docs/` and
`runs/` for the training process and results that produced them).

## Starting the application

```bash
cd DisasterVision-AI
PYTHONPATH=src .venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000/** — frontend and backend are one
process. First startup loads both checkpoints (a few seconds); watch for
`Pipeline ready on device: mps` (or `cuda`/`cpu`) in the logs.

Configuration is environment-variable driven (`src/api/config.py`):
`DV_STAGE1_CKPT`, `DV_STAGE2_CKPT`, `DV_IMG_SIZE`, `DV_BUILDING_THRESHOLD`,
`DV_MAX_UPLOAD_MB`, `DV_CORS_ORIGINS`, `DV_FRONTEND_DIR`.

## API endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Serves the frontend (`frontend/index.html`) |
| `/health` | GET | Readiness, device, loaded checkpoint epochs |
| `/api/v1/predict` | POST | Multipart form (`pre_image`, `post_image` files, optional `building_threshold`) → full structured result (building, damage, change analysis, severity, visualizations) |
| `/api/v1/report` | POST | JSON body (the exact `PredictResponse` from `/api/v1/predict`) → multi-page PDF assessment report |
| `/api/v1/info` | GET | API name/version |
| `/docs` | GET | Auto-generated OpenAPI/Swagger UI |

`/api/v1/predict` response includes: building pixel fraction + mean
probability + threshold used, damage classes detected + per-class pixel
count/fraction, image dimensions, inference time, checkpoint/device
provenance, four base64-PNG visualizations (original, building overlay,
damage overlay, combined) plus an optional change-map visualization,
`change_analysis`, and `severity`. Errors: 400 for bad/empty/mismatched
images, 413 for oversized uploads, 422 for missing/malformed fields
(native FastAPI/Pydantic validation), 500 (logged server-side) for
inference failures — including a NaN/Inf guard on model output before
it's ever returned. `change_analysis` and `severity` degrade
independently (`available: false` + a `message`) rather than failing the
whole response if their computation hits an edge case (e.g. no building
detected).

## Example workflow

1. Open the app, upload a pre-disaster image and a post-disaster image of
   the same location (PNG/JPEG/WEBP/TIFF, must match dimensions).
2. Optionally adjust the building-probability threshold.
3. Click **Analyze Images**.
4. Review the visualization tabs (Original / Building Localization /
   Damage Segmentation / Combined) and the summary cards.
5. Scroll to **Before vs After Change Analysis** for the change-map
   visualization and unchanged/affected building-area breakdown.
6. Scroll to **Disaster Severity Assessment** for the 0–100 model-derived
   severity score, label, and per-class area breakdown.
7. Click **Generate Assessment Report** to export everything above as a
   PDF.
8. Click **Analyze Another Image** to reset and try a different pair —
   the current result stays visible until a new analysis succeeds.

CLI alternative for local files, no browser needed:
```bash
PYTHONPATH=src .venv/bin/python3 src/inference/run_inference.py \
  --pre path/to/pre.png --post path/to/post.png --output out_dir/
```

## Testing / validation results

**Automated tests** (`tests/`, run with `PYTHONPATH=src .venv/bin/pytest`):
33 tests, all passing, against the *real* trained checkpoints and a real
xBD image pair — no mocked model, no fake checkpoints. Coverage:

- `test_health.py` — `/health` and `/api/v1/info`.
- `test_inference_api.py` — a full real `/api/v1/predict` call (asserts
  every response field is internally consistent, and every visualization
  is genuinely decodable PNG bytes), plus malformed-input handling:
  missing field (422), unsupported content type (400), empty file (400),
  corrupt image bytes (400), mismatched pre/post dimensions (400).
- `test_change_analysis.py` — `compute_change_analysis()` against
  synthetic masks with hand-computed expected pixel counts/fractions, the
  LOW/MODERATE/HIGH threshold boundaries, and the no-building/shape-
  mismatch edge cases.
- `test_severity.py` — `compute_severity()` and `count_buildings()`
  against synthetic masks with hand-computed expected scores, every
  LOW/MODERATE/HIGH/CRITICAL label boundary, the disagreeing-pixel
  exclusion rule, and the connected-component area filter.
- `test_report.py` — real PDF generation from a real `PredictResponse`
  (valid `%PDF`/`%%EOF` bytes, non-trivial size), a malformed-image-data
  rejection case, and the `/api/v1/report` endpoint end to end (valid
  body → 200 + PDF, invalid body → 422).

**Manual/scripted validation** (predates the automated suite):
`runs/inference_5tile_check/` — real-checkpoint inference run across 5
tiles spanning different disaster types (hurricane, earthquake,
wildfire), with saved building masks, damage masks, overlays, and panel
images for visual review. `src/inference/smoke_test.py` and
`src/training/smoke_test.py` are additional forward/backward-pass sanity
scripts used during development.

## Known limitations

- **Minor/major-damage classification is weak** (F1 0.128 / 0.155) —
  those two classes are frequently confused with their adjacent severity
  neighbors. Treat those specific predictions with caution; `destroyed`
  (F1 0.363) and building localization (Dice 0.705) are comparatively
  stronger. Change analysis and severity scoring inherit this weakness
  since both are derived from the same Stage 2 damage mask.
- **Detected building area** (used throughout change analysis and
  severity scoring) comes directly from the Stage 1 model's own
  prediction, not ground truth — its precision/recall (0.630 / 0.801)
  bounds how reliable every downstream "building area" figure can be.
- **`buildings_detected`** is a naive connected-components count, not
  true building-instance segmentation — dense/touching buildings
  undercount.
- Trained on **Tier1 only** (2,799 tiles), not the full xBD archive
  (Tier3 was explicitly out of scope for this pass).
- Internal inference resolution is capped at **256×256** (predictions are
  resized back to the original resolution, but fine detail below that
  internal resolution isn't resolved).
- The automated test suite (`tests/`) covers the API contract, the pure
  change-analysis/severity math, and PDF generation with real checkpoints
  — it is not a substitute for expert review of individual predictions,
  and does not evaluate segmentation accuracy beyond what the training
  runs already measured.
- The frontend's backend-status indicator checks once on page load; if
  the backend dies mid-session the indicator can go stale, though any
  actual analysis attempt still surfaces a clear "Could not reach the
  backend" error rather than failing silently.
- CORS defaults to permissive (`*`) for local/dev use; credentials are
  disabled since none are used.
- No authentication, database, or deployment/CI setup — intentionally out
  of scope for this prototype pass.
- No git repository has been initialized for this project yet.

## Disclaimer

DisasterVision AI is a research prototype. All predictions — building
detection, damage classification, before/after change statistics, and
the severity score — are outputs of machine learning models trained on a
public benchmark dataset, not verified ground truth. **The
Model-Derived Severity Score is explicitly not an official structural
safety, insurance, or disaster-risk rating.** Nothing in this
application's output should be used as the sole basis for evacuation,
insurance, resource-allocation, or safety decisions. See
[Known limitations](#known-limitations) above for the specific,
measured weaknesses of the current models.

## Future improvements

- Longer/full training runs (more epochs, larger internal resolution)
  once the current checkpoints' behavior is validated further.
- Address the minor/major-damage confusion specifically — candidates
  include focal loss, further class-weight tuning, or higher-resolution
  training crops so thin/fragmented damage regions survive downsampling.
- Per-building instance aggregation (connected components on the
  predicted masks is already used for the severity map's building count;
  true instance segmentation would make it a real building-count damage
  report, not just pixel-area statistics).
- CI pipeline running the existing `tests/` suite automatically.
- Live backend-health polling in the frontend.
- Containerized deployment, authentication, and rate-limiting before any
  public/multi-user deployment.
- A real map-based UI using actual geospatial coordinates (this pipeline
  currently has no geographic resolution for uploaded images).
