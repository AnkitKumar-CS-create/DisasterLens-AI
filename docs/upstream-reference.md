> Historical upstream documentation. See the [DisasterLens AI README](../README.md) for current setup, tests, and deployment.

# TerraShield AI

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
- [Building-Level Damage Assessment](#building-level-damage-assessment)
- [Confidence & Uncertainty](#confidence--uncertainty)
- [Model Calibration](#model-calibration)
- [Priority Scoring & Spatial Clustering](#priority-scoring--spatial-clustering)
- [Interactive Operational Map](#interactive-operational-map)
- [Severity / Risk Assessment](#severity--risk-assessment)
- [Automatic PDF Assessment Report](#automatic-pdf-assessment-report)
- [Inference pipeline](#inference-pipeline)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Starting the application](#starting-the-application)
- [Deployment](#deployment)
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
This repository's own code is MIT licensed (`LICENSE`); the xBD dataset and
any checkpoints trained on it are governed by xView2's own terms, are not
redistributed here, and are not covered by this repo's MIT license.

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

**Change regions** (`src/inference/change_regions.py` —
`extract_change_regions()`): the same whole-image aggregate above is also
broken into discrete, labeled regions — one entry per 8-connected
component of the detected building area (`ChangeAnalysis.regions` in the
API response), each with its bounding box, area, per-damage-class pixel
breakdown, dominant class, unchanged/affected/unclassified status, its own
NONE/LOW/MODERATE/HIGH change level, and a per-region severity score
(reusing `severity.py`'s weighting formula). Components smaller than the
same minimum-area threshold used for `buildings_detected` are dropped.
No new model inference — pure OpenCV connected-components analysis over
the existing masks. The frontend's "Change Regions" panel renders these as
numbered, clickable boxes over the change map (and a matching list below
it); `visualizations.change_regions_overlay` returns the same boxes
pre-drawn onto the change map as a flattened PNG, for consumers that don't
render the interactive overlay. This identifies *where* discrete change
happened; it is not building-instance segmentation (see `buildings_detected`
below for that same caveat). Regions themselves don't carry a confidence
or priority score — `building_assessment.buildings` (see "Building-Level
Damage Assessment" below) is the more granular unit those fields were
ultimately added to, and each building already links back to its source
region via `region_id`, so a region's own confidence/priority is always
available indirectly through its member buildings rather than duplicated
on the region record itself.

## Building-Level Damage Assessment

`src/inference/building_extraction.py` — `extract_buildings()`. Also pure
numpy/OpenCV, also derived entirely from the existing `building_mask`/
`damage_mask` — no new model inference, no new preprocessing.

**What this is not, first**: Stage 1 produces a per-pixel *binary*
building mask, not individual building instances — the model has no
notion of "building #3 vs building #4" the way a real instance-
segmentation model (e.g. Mask R-CNN) would. xBD's *training* labels do
carry individual building polygons (162,787 of them, per
`docs/data_audit_report.md`), but that ground truth exists only for the
fixed training archive — it is never available for arbitrary pre/post
pairs uploaded through the live API, which is the only input this module
ever sees. So a "building" in `BuildingAssessment.buildings` is a
connected-component candidate, same fundamental approximation as a change
region or `severity.buildings_detected` — not true building-instance
segmentation.

**What Sprint 2 adds beyond a region**: a change region is one connected
component of the *whole* detected building area regardless of damage
status — a row of five pixel-connected houses where three are damaged and
two are not is reported as a single region with one blended, majority-vote
damage class. Building extraction sub-divides each region's own pixel
footprint by damage status (unchanged / affected / unclassified) **before**
running a second connected-components pass within each status group — so
that same row of five houses becomes (at least) two buildings: a damaged
sub-cluster and an undamaged sub-cluster, each internally status-
homogeneous. This only ever splits where the model's *own* per-pixel
damage classification already disagrees within a component — never a
fabricated or interpolated boundary — and it is still bounded by the same
connected-component limitation: two adjacent, touching buildings that
share the same damage status still merge into one record.

**Building-to-region association**: every building's pixels are a strict
subset of exactly one region's pixels (regions are computed first, at
coarser-or-equal granularity; buildings are extracted from within one
region's footprint at a time), so a building can never span more than one
region, by construction — `BuildingInstance.region_id` reproduces the
exact same region numbering `ChangeAnalysis.regions` already uses, so a
client can cross-reference `change_analysis.regions[region_id - 1]`
directly.

Each building carries a `building_id`, `region_id`, bounding box,
**centroid** (Sprint 5: the bbox midpoint in pixels, so map-style clients
don't need to recompute it — image-space, not geographic, exactly like
`AffectedZone.centroid`), area, per-class pixel breakdown, `damage_class`
(dominant, ties favor the more severe class — same rule as regions),
`status`, `affected_fraction`, `change_level`, and a per-building
`severity_score` (reusing `severity.py`'s weighting formula). Because a
building's pixels are
already status-homogeneous by construction, `affected_fraction` and
`change_level` correlate almost entirely with `status` at this
granularity (unchanged/unclassified → LOW, affected → HIGH) — an honest
consequence of the status-first partitioning, not an independent signal.

The frontend's **Inspect** panel (in the "Before vs After Change Analysis"
section) toggles between **Regions** and **Buildings** on the same
numbered-box overlay and list, reusing the Sprint 1 interaction rather
than duplicating it — building rows additionally show which region they
came from.

## Confidence & Uncertainty

`src/inference/uncertainty.py`. Also pure numpy/OpenCV, also derived
entirely from an output the pipeline already produces — no new model
inference, no retraining, no ensembling, and no calibration/temperature-
scaling applied to the model's own outputs.

**What "confidence" actually is**: Stage 2 already computes a full 5-class
softmax distribution per pixel (`damage_logits_256`) to pick the argmax
class for `damage_mask` — every request, this project already had that
signal in memory and simply discarded it after the argmax. Sprint 3 keeps
it: `BuildingInstance.confidence` is the mean softmax **max-class-
probability** over a building's pixels — a standard, widely-used single-
forward-pass confidence proxy. `mean_margin` (gap between the top-1 and
top-2 classes) and `mean_entropy` (spread across all 5 classes,
normalized 0–1) are computed the same way, from the same softmax.

**What it is explicitly NOT**: a calibrated probability of correctness,
or the output of any ensemble/MC-dropout/Bayesian method — none of which
this project implements. Every confidence value is a **relative ranking
signal** ("this prediction was more/less confident than that one"), never
"there is an N% chance this is correct."

**Where the HIGH/MEDIUM/LOW thresholds actually came from**: measured
directly against the real trained Stage 2 checkpoint over the full
validation split (458 tiles, 2,210,292 true-building pixels), bucketing
per-pixel max-softmax-probability against whether the argmax prediction
matched the ground-truth label:

| max_prob bucket | measured pixel accuracy |
|---|---|
| 0.20 – 0.50 | ~24% – 39% |
| 0.50 – 0.80 | ~43% – 71% |
| 0.80 – 0.95 | ~72% – 84% |
| 0.95 – 1.00 | ~96% |

The relationship is roughly monotonic but **not well-calibrated** — at
confidence ≈0.50 the measured accuracy is only ≈43%, well below the
nominal 50% a calibrated model would imply. This is a known property of
raw softmax outputs, not something this sprint corrects. `LOW` / `MEDIUM`
/ `HIGH` sit at the two points in that curve where accuracy shifts to a
clearly different regime: **confidence < 0.50 → LOW**, **0.50–0.80 →
MEDIUM**, **≥ 0.80 → HIGH** (echoed in every response as
`building_assessment.confidence_thresholds`, so nothing is a black box).
These cut points were measured at *pixel* granularity; `confidence` is a
*mean over a building's pixels*, and the same cut points are applied to
that mean as a practical, consistent choice — the exact bucket-accuracy
percentages were not separately re-validated at building-aggregate
granularity (averaging reduces variance, so a building's mean confidence
sits closer to the middle of the range than an individual pixel's).

**Review-required logic** (`BuildingInstance.review_required` +
`review_reasons`) — a building is flagged if *any* of these independently
hold, each recorded by name so the reason is never hidden:

| Reason | Rule |
|---|---|
| `low_confidence` | `confidence_level == "LOW"` |
| `ambiguous_margin` | `mean_margin < 0.15` (echoed as `ambiguous_margin_threshold`) — the top two classes were close |
| `severe_damage_uncertain` | `damage_class` is major-damage/destroyed (echoed as `severe_damage_classes`) and confidence isn't HIGH — a wrong call here has higher consequence than on a minor case |
| `stage_disagreement` | `status == "unclassified"` — Stage 1 and Stage 2 already disagree on this pixel group, an existing signal reused, not a new one |

`ambiguous_margin_threshold` (0.15) is a documented, defensible round
number, not empirically fit like the confidence thresholds — a margin
that small means the runner-up class carried at least 3/4 as much
probability mass as the winner. `severe_damage_classes` reuses
`severity.py`'s own major/destroyed split, not a new severity judgment.

The frontend's **Buildings** inspect mode shows a confidence dot and flag
icon per building (hover/focus for the exact reasons) — see "Priority
Scoring & Spatial Clustering" below for the full dashboard and filter/sort
controls, which now cover confidence alongside priority and damage
severity in one place.

## Model Calibration

`src/inference/calibrate_confidence.py` (analysis script, run once offline)
+ `src/inference/uncertainty.py`'s `compute_calibrated_max_prob` (applied
every request). Sprint 7. **Additive, not a replacement**: everything in
"Confidence & Uncertainty" above — raw `confidence`, `confidence_level`,
`review_required`, and `priority_score` — is completely unchanged by this
feature and remains uncalibrated, for backward compatibility and
stability. This sprint adds a second, separate field,
`BuildingInstance.calibrated_confidence`, alongside it.

**Method**: post-hoc **temperature scaling** (Guo et al. 2017), the
standard, simplest neural-network calibration technique — a single scalar
`T` fit by minimizing cross-entropy of `logits / T` against the true
labels, over the *entire real validation split* (458 tiles, 2,210,292
true-building pixels — the same population, and independently
reproducing almost exactly the same raw-bucket-accuracy numbers, as
"Confidence & Uncertainty"'s original measurement) using LBFGS. No
retraining, no new model, no ensembling: the model's logits are
unchanged, only how they're converted to a displayed probability is
recalibrated. Dividing every logit by a positive scalar cannot change
which class has the highest value, so **calibration never changes
`damage_class`, `status`, or any other prediction** — only how confident
that unchanged prediction is reported as being.

**Measured result** (real trained checkpoint, real validation split,
`docs/calibration_report.json` — regenerate with
`python src/inference/calibrate_confidence.py`):

| | Temperature | ECE (lower is better) |
|---|---|---|
| Raw | 1.0 (by definition) | 0.068 |
| Calibrated | **1.13** | **0.043** |

T > 1.0 means Stage 2's raw softmax was overconfident (a well-known
property of modern CNNs) — dividing logits by 1.13 softens the
distribution toward less extreme probabilities. Expected Calibration
Error (ECE, standard 10-bin) dropped from 0.068 to 0.043: a genuine,
measured ~37% reduction in the gap between stated confidence and actual
accuracy — **not** perfect calibration (T this close to 1.0 was never
going to fully close that gap), but a real, honestly-measured
improvement, not a claimed one.

**API**: every `BuildingInstance` gets a `calibrated_confidence` field
(temperature-scaled `confidence`); `BuildingAssessment` echoes
`calibration_available` and `calibration_temperature` for the response as
a whole. `GET /api/v1/calibration` serves the full report (fitted
temperature, ECE before/after, per-bucket accuracy tables, validation-set
size) read-only, independent of any one upload — it describes the loaded
Stage 2 checkpoint itself. If no `docs/calibration_report.json` is found
at startup, everything degrades gracefully to `temperature=1.0` /
`calibration_available=false` (`calibrated_confidence` then equals raw
`confidence` exactly) — the same available/message pattern used
throughout this API, never a fabricated calibration.

The frontend's new **Model Calibration** panel (visible once any analysis
completes) shows the fitted temperature, both ECE values, and a
reliability diagram — measured accuracy vs. confidence-bucket midpoint,
raw and calibrated series, against the perfect-calibration diagonal — so
the improvement is something a user can actually see, not just a claimed
number. Per-building calibrated confidence is also shown alongside raw
confidence in the map's Selection panel.

## Priority Scoring & Spatial Clustering

`src/inference/priority.py` and `src/inference/clustering.py`. Also pure
Python/numpy, also derived entirely from fields Sprints 1-3 already
attached to each building — no new model inference, no new inputs.

### Priority scoring

**Formula** (deliberately a two-term sum, not a multi-factor weighted
blend, so it stays explainable in one sentence):

```
priority_score = min(100, (severity_score or 0) + (10 if review_required else 0))
```

A building's own `severity_score` (0-100, already the project's one
established damage-magnitude number) is the dominant term. A flat
**+10-point bonus** applies if the building is `review_required` (Sprint
3) — a building the system itself is uncertain about carries real urgency
regardless of whether its severity estimate can be trusted, and shouldn't
silently rank below an equally-scored but fully-confident building. The
result is clamped to 0-100.

**Deliberately excluded** as separate weighted terms (documented in full
in `priority.py`'s module docstring):
- `affected_fraction` and `confidence` — already reflected in
  `severity_score` and `review_required` respectively; adding them again
  as separate weighted terms would double-count the same signal, not add
  new information.
- **Building area (pixels)** — without geographic resolution (no GSD),
  a larger pixel footprint does not reliably mean a larger real-world
  building within one image, let alone across different uploads. Scoring
  on it would imply a physical-size claim this project cannot support.
  It remains visible as context (`BuildingInstance.area`) but isn't scored.
- **Spatial/zone context** as a term of *this formula* — a building's
  `severity_score`/`review_required` bonus above never reads which zone
  it lands in, so this function stays independently explainable from a
  single building's own fields. Sprint 13 does add a narrow, explicit,
  opt-in zone-density bonus, but as a separate second pass run *after*
  this function and *after* clustering — see "Zone-density priority
  bonus (Sprint 13)" below for why that stays acyclic rather than
  reintroducing the circular dependency this bullet used to rule out.

**Levels**: `LOW` / `MEDIUM` / `HIGH` / `CRITICAL` at the same 25/50/75
quartile cut points as `severity.py`'s `SEVERITY_LEVEL_THRESHOLDS` —
reused deliberately (priority_score's dominant term IS severity_score on
that same 0-100 scale), not reinvented.

**Reasons** (`priority_reasons`): one damage-class reason (`severe_damage`
/ `moderate_damage` / `unclassified_disagreement` / `no_damage_detected`)
plus every one of the building's own Sprint 3 `review_reasons` verbatim
when `review_required` is true — reused directly, never re-derived under
new names.

### Spatial clustering into affected zones

**What a "zone" is**: a spatially-connected group of buildings — by
pixel-space bounding-box centroid distance only (this pipeline has no
geographic resolution for uploaded images, the same standing limitation
as `change_analysis.py`'s pixel-area figures) — that contains at least
one `status=="affected"` building. **Not an official administrative
boundary, evacuation zone, or verified geographic designation** — a
model-derived spatial grouping for triage only.

**Methodology**: real **DBSCAN** (Sprint 14) — two buildings are
"neighbors" iff their bbox-centroid pixel distance is `<= cluster_distance_px`
(default 100px, **configurable per request** via `/api/v1/predict`'s
`cluster_distance_px` form field, 1-2000 range). A building is a **core**
point if it has `>= min_samples` neighbors, counting itself (the standard
scikit-learn convention; **configurable per request** via `min_samples`,
default **1**, range 1-50). Core points that neighbor each other join the
same cluster (plain union-find over core-core edges only — no new
dependency, the same fundamental "group by connectivity" operation
`change_regions.py` already does via `cv2.connectedComponents`, just on
sparse point coordinates). Non-core **border** points join whichever core
point's cluster they neighbor, without merging two different core
clusters together the way naive single-linkage would. Points that are
neither core nor bordering any core point are **noise** — excluded from
every zone (`zone_id: null`). A candidate cluster (core + border members)
is kept as a zone only if it contains at least one `affected`-status
building; a pure-unchanged cluster is discarded (undamaged buildings that
happen to be nearby, not an "affected zone").

**`min_samples=1` is intentionally the exact backward-compatible
default**: every point trivially has ≥1 neighbor (itself), so every point
is core, there is no noise, and the algorithm reduces to plain
single-linkage connected-components — Sprint 4's original behavior,
byte-for-byte. Real noise/outlier filtering only activates when a caller
opts in with `min_samples > 1`.

**Why `status=="unclassified"` buildings are excluded from clustering**:
on real xBD tiles, Stage 1/Stage 2 disagreement pixels are frequently
numerous small fragments scattered throughout a scene (183 of 251
buildings on one real tile during Sprint 3 verification). Including them
in the clustering pool risks exactly what "don't cluster unrelated
distant buildings together" warns against: a chain of small disagreement
fragments could bridge two genuinely separate affected areas into one
artificially large zone. Only confirmed classifications
(`status in {"affected", "unchanged"}`) participate; `unclassified`
buildings still appear in the response with `zone_id: null`.

**Known limitation — chaining**: at the default `min_samples=1`, this is
still plain single-linkage, which can merge a long line of buildings into
one zone even though the two ends are farther apart than
`cluster_distance_px`, if each consecutive pair is within threshold of
its neighbor. Raising `min_samples` mitigates this (a thin chain of
buildings with too few neighbors each stops being core, so it can no
longer bridge two denser areas) but doesn't eliminate it — a chain thick
enough to keep every link a core point can still merge. This is a
well-understood property of the algorithm, not a bug.

**Zone fields**: `building_count` (total, including unchanged buildings
kept for context) vs. `affected_building_count` (the damaged subset),
`severe_building_count`, `review_required_count`, `average_severity` /
`average_confidence` (means across all members), `priority_score` (the
**maximum**, not average, of its members' scores — a zone's urgency is
set by its worst building, not diluted by calmer neighbors),
`dominant_damage_class` (most common among affected members only),
`bbox`/`centroid` (pixel coordinates), and `building_ids` for zone →
building drill-down. Every building also carries a `zone_id` back-reference.

### Zone-density priority bonus (Sprint 13)

`src/inference/zone_priority.py`. The one item from the "deliberately
excluded" list above that this project does end up implementing — as a
narrow, explicit, **opt-in second pass**, not a reversal of the original
reasoning.

**Why this isn't the circular dependency the original design ruled out**:
that concern was about zone *membership* feeding back into clustering
itself. Clustering (`clustering.py`) is completely unmodified and still
never reads `priority_score`. This bonus instead runs strictly
one-directionally, after zone geometry is already final:

```
buildings → priority_score (unchanged) → clustering (unchanged, geometry only)
          → zone stats → zone density → bonus applied back to member buildings
          → zone priority_score/priority_level recomputed (so it isn't stale)
```

Density is read from already-finished zone geometry and never fed back
into who's in which zone — acyclic, not circular.

**What `density` means**: `affected_building_count / (bbox width × bbox
height)` — buildings per square pixel, **within one analysis only**. No
physical/real-world area unit is implied (this pipeline has no geographic
resolution for uploaded images, the same standing limitation as
clustering above), and there is no cross-image "typical density"
baseline — this project has never measured one, and inventing an
absolute threshold would be a fabricated claim. `density` is only ever a
**relative** comparison among the zones present in the same response.

**Which zones get the bonus**: zones at or above the **75th percentile**
of `density` among that response's own zones — reusing the same
25/50/75 quartile vocabulary already established for severity/priority
levels, rather than inventing a new absolute cutoff with no calibration
data behind it. Requires at least 2 zones with a genuine spread in
density (not all identical); with fewer than that, "denser than the
rest" isn't a meaningful comparison, so nothing is bonused.

**Bonus size**: a flat **+5** (half of the review-required bonus above),
added to `priority_score` and clamped to 100 — deliberately smaller than
the review-required bonus, so zone density can nudge a building's
priority without ever outweighing its own actual severity or
review-required standing. `"dense_affected_zone"` is appended to the
building's `priority_reasons` when this applies. Every zone's own
`priority_score`/`priority_level` (max of its members) is then
recomputed so it's never stale relative to the buildings it aggregates.

`ZoneAssessment` echoes `density_bonus` (5.0) and
`density_bonus_percentile` (75.0) on every response for transparency;
each `AffectedZone` carries its own `density` and `dense_affected_zone`.

### Frontend surfacing of zone density & DBSCAN (Sprint 15)

Sprints 13 and 14 added real backend fields/parameters
(`density`/`dense_affected_zone`/`density_bonus` and `min_samples`) that
the frontend never exposed — the UI still only showed what Sprint 4
originally displayed, even though every response already carried the
newer data. Sprint 15 is a **frontend-only** change (no backend logic
touched) that closes that gap:

- A **Zone density (min_samples)** number input (1-50, default 1) sits
  next to the existing Building threshold control and is sent as the
  `min_samples` form field on `/api/v1/predict` — previously only
  reachable by calling the API directly. Default `1` preserves the exact
  original single-linkage behavior (see "Spatial Clustering" above).
- The map's zone **Selection card** now shows a **Density** row
  (`density`, in scientific notation since it's buildings/px², plus
  `(dense)` when applicable) and, for a `dense_affected_zone`, a badge
  stating the exact `density_bonus` its members received.
- A building's Selection card now shows a **◆ Dense zone bonus** badge
  whenever `"dense_affected_zone"` is present in its `priority_reasons`
  — shown independently of the existing `review_required` badges, since
  the two are unrelated signals.
- The Zones list (Inspect panel) appends `· dense` to a dense zone's row
  for at-a-glance scanning, alongside its existing affected/total count.

### Frontend

A **Triage Overview** dashboard (6 tiles: total buildings, critical/high
priority, affected zones, review-required, average confidence, severe
damage) sits at the top of every analysis, all real numbers computed from
the actual response. The **Inspect** panel gained a third **Zones** mode
alongside Regions/Buildings (same numbered-box-overlay-and-list
interaction, not a separate UI) — selecting a zone opens a drill-down
panel listing its member buildings. **Buildings** mode rows now show a
priority badge (the primary signal for "look at this first") plus a small
confidence dot, and filter/sort controls cover needs-review, priority
level, damage class, confidence level, and four sort orders (priority,
area, confidence, severity).

## Interactive Operational Map

`frontend/static/js/app.js`, `frontend/index.html`,
`frontend/static/css/style.css`. Frontend-only — no new backend
computation, no new model inference; it plots data Sprints 1-4 already
compute (`bbox`/`centroid` on buildings and zones, `priority_level`,
`damage_class`, `review_required`) on an interactive pan/zoom view of the
analyzed image.

**Image-space, not real-world geographic coordinates — read this before
trusting anything the map shows as a location.** This pipeline has no
ground sample distance (GSD) or geographic resolution for uploaded
images — an xBD tile carries no trustworthy latitude/longitude, and this
project never invents any. Every position on the map (building markers,
zone outlines, pan/zoom) is expressed in **pixel coordinates of the
uploaded post-disaster image**, the same `bbox`/`centroid` fields the API
already returns. The map's header carries a permanent on-screen
disclaimer to this effect, and it is never presented as, or convertible
to, a real geographic map — no tile layer, no lat/lon, no distance-in-
meters claim anywhere in the UI. Treat it as an *operational* map (like a
building floor plan) rather than a *geospatial* one.

**Why no mapping library**: Leaflet/MapLibre/etc. exist to project real
geographic tiles and coordinates — there are none here to project. Instead
`app.js` implements a small hand-rolled pan/zoom engine: the analyzed
image is the "basemap" inside a `transform: translate() scale()`
container (`mapWorld`), building markers are positioned by CSS percentage
of image width/height (so they stay correctly placed at any zoom level
without recomputation), and zone outlines are plain SVG `<rect>`s in a
`viewBox="0 0 imgWidth imgHeight"` layer sharing the same pixel space
directly — no coordinate conversion needed since SVG user units already
equal image pixels.

**Interaction**: scroll-to-zoom (cursor-anchored — the point under the
mouse stays fixed as you zoom, the standard feel for a pan/zoom control),
click-drag to pan, and +/−/reset buttons. Clicking a building marker or a
zone outline opens the same **Selection** detail card either way (building:
damage class, status, confidence, severity, priority score, region/zone,
review-required reasons; zone: building/affected/severe/review-required
counts, average confidence/severity, dominant damage class, plus an
embedded drill-down list of the zone's own buildings, itself clickable to
select an individual building without leaving the card).

**Map ↔ dashboard linking, one source of truth**: `state.selectedEntity =
{ type, id }` is the single place selection lives. A generic
`data-item-type`/`data-item-id` attribute pair (not `data-item-id` alone —
buildings and zones both number from 1, and the map is the first place
both are ever visible simultaneously, so type-qualifying the id is what
prevents a zone and a building from cross-highlighting each other by
accident) is applied to every selectable element across all three
surfaces — image-overlay boxes, Inspect-panel list rows (including the
Zones drill-down list), and map markers/zone-shapes — so selecting on any
one surface highlights consistently on all of them through one shared
`selectItem(type, id, item)` call, with no per-surface duplicate
highlighting logic. Filters work the same way: the map's own Priority/
Damage/Needs-review-only controls read and write the exact same
`state.buildingFilters` object and `applyBuildingFilters()` function the
Inspect panel's Buildings-mode filters already used (Sprint 4) — changing
either surface's controls updates both, so there is exactly one filter
engine, not a map-side copy of Inspect-panel logic.

**Priority visualization**: building markers and zone-outline fill/stroke
are colored by `priority_level` (the same LOW/MEDIUM/HIGH/CRITICAL scale
and colors as the Triage Overview dashboard and Inspect panel — one color
mapping, defined once), with a floating legend always visible on the map.
A small badge dot marks `review_required` buildings independent of their
priority color, since a LOW-priority building can still need review (low
confidence isn't the same signal as high severity).

**Known limitations specific to the map**:
- It renders only buildings/zones already present in the response — it
  adds no new detection, clustering, or scoring of its own.
- Marker placement is exact to the pixel `centroid` the backend computed;
  at low zoom, visually dense clusters of markers can overlap — zoom in
  (scroll or the `+` button) to separate them, the same way the existing
  overlay-box view already required for dense regions.
- No offline/cached basemap — the "basemap" is the same base64-PNG the
  `/api/v1/predict` response already returns, so there is nothing extra to
  fetch, but also nothing to display before that response arrives (see
  "Testing / validation results" for the loading/empty states covered).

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
resolution/inference time, a **Triage Overview** summary (Sprint 16 —
total buildings, critical/high priority, affected zones, review-required
count, average confidence, severe damage — the exact same real numbers
and formula as the frontend dashboard, computed from the same
`building_assessment`/`zone_assessment` fields so the PDF and the live
dashboard can never disagree), the input pre/post images, all four model
visualizations, the full damage-class breakdown table, the before/after
change-analysis summary, the severity assessment (score, label, weights,
thresholds), a **Building Priority Summary** table (Sprint 16 — the top
15 buildings by `priority_score`, honestly captioned "N of M shown" when
truncated, since a real tile can have 200+ buildings), an **Affected
Zones** table (Sprint 16 — every zone, its priority/density, and the
exact `cluster_distance_px`/`min_samples`/density-bonus parameters used),
model/checkpoint provenance (now including the confidence-calibration
temperature), technical statistics, and a disclaimer page — the same
disclaimer language used throughout this README and the UI.

**Sprint 16 — why this needed updating**: the PDF was written very early
(before Sprints 3/4/7/13/14 added confidence, priority, zones,
calibration, and zone density) and had never been updated since; it
still explicitly claimed "the current API does not expose per-pixel
Stage 2 softmax confidence" long after Sprint 3 added exactly that. The
PDF now surfaces the same real per-building/per-zone data the frontend
dashboard has shown since Sprint 4 — no new backend
computation, no new dependency (still pure `reportlab`), pure
presentation-layer additions to `generate_report_pdf()`.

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
git clone https://github.com/soyebmohammad03-dev/TerraShield-AI.git
cd TerraShield-AI
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Requires the trained checkpoints at `checkpoints/stage1/best.pt` and
`checkpoints/stage2/best.pt` (produced by `src/training/train_stage1.py`
and `train_stage2.py` — not included in this repo; see `docs/` and
`runs/` for the training process and results that produced them).

## Starting the application

```bash
cd TerraShield-AI
PYTHONPATH=src .venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000/** — frontend and backend are one
process. First startup loads both checkpoints (a few seconds); watch for
`Pipeline ready on device: mps` (or `cuda`/`cpu`) in the logs.

Configuration is environment-variable driven (`src/api/config.py`):
`TERRASHIELD_STAGE1_CKPT`, `TERRASHIELD_STAGE2_CKPT`, `TERRASHIELD_CALIBRATION_REPORT`, `TERRASHIELD_IMG_SIZE`,
`TERRASHIELD_BUILDING_THRESHOLD`, `TERRASHIELD_MAX_UPLOAD_MB`, `TERRASHIELD_RATE_LIMIT_PER_MINUTE`,
`TERRASHIELD_API_KEY`, `TERRASHIELD_CORS_ORIGINS`, `TERRASHIELD_FRONTEND_DIR`.

## Deployment

**Docker** (Sprint 8) — `Dockerfile` + `docker-compose.yml`, one command:

```bash
docker compose up --build
```

Checkpoints and the dataset are **never baked into the image** (same
bring-your-own policy as local installs — see "Dataset" above); the
compose file mounts `./checkpoints` (required) and `./docs` (optional —
carries `calibration_report.json` if you've generated one) read-only into
the container. No GPU/MPS is assumed at build time —
`inference/pipeline.py`'s device selection already falls back
MPS → CUDA → CPU automatically, so the same image runs correctly (just
slower) on a CPU-only host; the frontend's loading view says so honestly
rather than always claiming Apple Silicon. Configuration is the same
`TERRASHIELD_*` environment variables as a local run, settable under `environment:`
in `docker-compose.yml`.

*(This image was built and reviewed for correctness in this environment,
but not actually run through `docker build`/`docker compose up` here — no
Docker daemon was available in the sandbox this was developed in. The
underlying `uvicorn api.main:app --app-dir src` invocation the container
runs is the exact command already used and tested for every local run
throughout this project.)*

**Rate limiting** (Sprint 8) — `src/api/rate_limit.py`, applied to the two
compute-heavy endpoints (`POST /api/v1/predict`, `POST /api/v1/report`)
only. A plain in-memory per-client-IP sliding-window limiter — no new
dependency (no slowapi/Redis) — configurable via `TERRASHIELD_RATE_LIMIT_PER_MINUTE`
(default 20/minute; `0` disables it). Exceeding the limit returns
`429 Too Many Requests` with a `Retry-After` header and a plain-English
message, which the frontend surfaces through its existing generic error
banner (no special-casing needed — the message is already self-
explanatory). Not distributed: state lives in one process's memory, reset
on restart, not shared across multiple workers/replicas — see "Known
limitations".

**Authentication** (Sprint 12) — `src/api/auth.py`, applied to the same
two endpoints as rate limiting. A single shared API key (constant-time
comparison, `hmac.compare_digest`), not accounts/sessions/JWTs — this
project has no per-user data to separate, so a shared secret is the right
size of solution for "stop anyone who finds the URL from calling this",
not multi-tenant access control. **Disabled by default** — set
`TERRASHIELD_API_KEY` to enable; unset/empty (the default) means every request is
accepted with zero configuration, exactly as before this sprint. When
enabled, the frontend sends it back as an `X-API-Key` header; if a
request comes back `401`, the frontend shows a small modal prompting for
the key, stores it in `sessionStorage` (cleared when the tab closes, not
persisted long-term), and automatically retries the action that failed —
no separate "log in" step. `/health`, `/api/v1/info`, and
`/api/v1/calibration` stay unauthenticated (operational/read-only
endpoints, not user data).

## API endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Serves the frontend (`frontend/index.html`) |
| `/health` | GET | Readiness, device, loaded checkpoint epochs |
| `/api/v1/predict` | POST | Multipart form (`pre_image`, `post_image` files, optional `building_threshold`, optional `cluster_distance_px`, optional `min_samples`) → full structured result (building, damage, change analysis, building-level assessment, zone assessment, severity, visualizations). Rate-limited + API-key-protected (Sprints 8/12, see "Deployment") |
| `/api/v1/report` | POST | JSON body (the exact `PredictResponse` from `/api/v1/predict`) → multi-page PDF assessment report. Rate-limited + API-key-protected |
| `/api/v1/calibration` | GET | Sprint 7: the fitted temperature-scaling report for the loaded Stage 2 checkpoint (not tied to any one upload) — see "Model Calibration" |
| `/api/v1/info` | GET | API name/version |
| `/docs` | GET | Auto-generated OpenAPI/Swagger UI |

`/api/v1/predict` response includes: building pixel fraction + mean
probability + threshold used, damage classes detected + per-class pixel
count/fraction, image dimensions, inference time, checkpoint/device
provenance, four base64-PNG visualizations (original, building overlay,
damage overlay, combined) plus optional change-map and change-regions-
overlay visualizations, `change_analysis` (including its `regions` list —
see "Before vs After Change Analysis" above), `building_assessment`
(its `buildings` list, each carrying confidence/review/priority/zone
fields — see "Building-Level Damage Assessment", "Confidence &
Uncertainty", and "Priority Scoring & Spatial Clustering" above),
`zone_assessment` (its `zones` list — see "Priority Scoring & Spatial
Clustering" above), and `severity`. Errors: 401 if an API key is
configured and missing/wrong (Sprint 12), 400 for bad/empty/mismatched
images, 413 for oversized uploads, 422 for missing/malformed fields
(native FastAPI/Pydantic validation), 429 if rate-limited (Sprint 8), 500
(logged server-side) for inference failures — including a NaN/Inf guard
on model output before it's ever returned. `change_analysis`, `building_assessment`,
`zone_assessment`, and `severity` degrade independently
(`available: false` + a `message`) rather than failing the whole response
if their computation hits an edge case (e.g. no building detected) — note
`building_assessment.available` and `zone_assessment.available` mean
something slightly different from the others: they are only `false` if
the computation itself raised an error, since a legitimate zero-building
or zero-zone result is still `available: true` with an empty list.

## Example workflow

1. Open the app, upload a pre-disaster image and a post-disaster image of
   the same location (PNG/JPEG/WEBP/TIFF, must match dimensions).
2. Optionally adjust the building-probability threshold and the zone
   density (`min_samples`) control — see "Priority Scoring & Spatial
   Clustering" for what each one changes.
3. Click **Analyze Images**.
4. Review the **Triage Overview** dashboard at the top — total buildings,
   critical/high-priority count, affected zones, review-required count,
   average confidence, and severe-damage count, all real numbers from
   this analysis.
5. Review the visualization tabs (Original / Building Localization /
   Damage Segmentation / Combined) and the summary cards.
6. Scroll to **Before vs After Change Analysis** for the change-map
   visualization, unchanged/affected building-area breakdown, and the
   **Inspect** panel — numbered, clickable boxes on the map (and a
   matching list below it); toggle between **Regions** (discrete change
   regions), **Buildings** (status-homogeneous sub-clusters, each showing
   a priority badge, a confidence dot, and a ⚑ flag when it needs review),
   and **Zones** (spatially-clustered affected areas — click one to drill
   down into its member buildings). Filter/sort controls narrow the
   Buildings list by review status, priority, damage class, or confidence,
   and sort by priority/area/confidence/severity.
7. Scroll to **Disaster Severity Assessment** for the 0–100 model-derived
   severity score, label, and per-class area breakdown.
8. Click **Generate Assessment Report** to export everything above as a
   PDF.
9. Click **Analyze Another Image** to reset and try a different pair —
   the current result stays visible until a new analysis succeeds.

CLI alternative for local files, no browser needed:
```bash
PYTHONPATH=src .venv/bin/python3 src/inference/run_inference.py \
  --pre path/to/pre.png --post path/to/post.png --output out_dir/
```

## Testing / validation results

**Automated tests** (`tests/`, run with `PYTHONPATH=src .venv/bin/pytest`):
142 tests, all passing, against the *real* trained checkpoints and a real
xBD image pair — no mocked model, no fake checkpoints. Coverage:

- `test_health.py` — `/health` and `/api/v1/info` against the real running
  pipeline, plus an isolated-app test that a missing/corrupt checkpoint
  degrades `/health` to `not_ready` instead of crashing ASGI startup.
- `test_inference_api.py` — a full real `/api/v1/predict` call (asserts
  every response field is internally consistent, every visualization is
  genuinely decodable PNG bytes, every `change_analysis.regions` entry has
  consistent, in-range values sorted by area, every
  `building_assessment.buildings` entry has consistent, in-range values
  whose `region_id` matches a real region in the same response, every
  building's confidence/review fields are self-consistent with the
  response's own echoed thresholds — e.g. a `low_confidence` review reason
  really does correspond to `confidence_level == "LOW"` — and every
  building's priority fields plus every real `zone_assessment.zones` entry
  are internally consistent and cross-traceable in both directions
  (building.zone_id ↔ zone.building_ids), every building's `centroid`
  is exactly its bbox midpoint (Sprint 5), and every building's
  `calibrated_confidence` is in-range and consistent with
  `calibration_available` (Sprint 7)), plus malformed-input handling:
  missing field (422), unsupported content type (400), empty file (400),
  corrupt image bytes (400), mismatched pre/post dimensions (400), and
  (Sprint 7) a real `GET /api/v1/calibration` call whose bucket pixel
  counts sum to exactly its own `val_true_building_pixels`. (Sprint 14) a
  second real `/api/v1/predict` call with `min_samples=3` against the
  same sample pair confirms `zone_assessment.min_samples` echoes back
  correctly, `zone_count` never exceeds the `min_samples=1` baseline, and
  — confirmed on this real tile, not assumed — at least one building
  ends up as genuine DBSCAN noise (`zone_id: null`, correctly excluded
  from the zone-density bonus).
- `test_change_analysis.py` — `compute_change_analysis()` against
  synthetic masks with hand-computed expected pixel counts/fractions, the
  LOW/MODERATE/HIGH threshold boundaries, the no-building/shape-mismatch
  edge cases, and that its `regions` output is consistent with the
  whole-image aggregate.
- `test_change_regions.py` — `extract_change_regions()` against synthetic
  masks with hand-computed area/bbox/class-breakdown/severity values, the
  minimum-area filter, the more-severe-wins tie-break rule, and region
  count stability under trivial mask translation.
- `test_building_extraction.py` — `extract_buildings()` against synthetic
  masks with hand-computed area/status/severity values: a region splitting
  into multiple status-homogeneous buildings, region-id numbering matching
  `extract_change_regions()` exactly, a building's bbox always contained
  within its region's bbox, two same-status components still merging
  (documents the connected-component limitation), the minimum-area filter
  applied to sub-clusters, the no-buildings/shape-mismatch edge cases, and
  (Sprint 5) `centroid` is exactly the bbox midpoint.
- `test_uncertainty.py` — `compute_pixel_uncertainty()` against synthetic
  logits with hand-computed max-probability/margin/entropy values (a
  peaked distribution vs. a uniform one), every confidence-level boundary,
  nearest-neighbor resize alignment, (Sprint 7) `compute_calibrated_max_prob()`
  hand-computed at T=1.0 (reproduces raw exactly) and T=2.0, plus a proof
  that temperature scaling never changes argmax, and
  `attach_confidence_to_buildings()` against synthetic buildings covering
  each review_reasons rule
  individually, in combination, and a case that needs no review at all,
  plus (Sprint 7) `calibrated_confidence` defaulting to raw `confidence`
  when no calibration array is supplied, and taking an independently
  supplied value without disturbing confidence_level/review_required.
- `test_pipeline.py` (Sprint 8) — `_load_calibration()` against a missing
  file, a directory in place of a file (the classic Docker single-file
  bind-mount gotcha), malformed JSON, valid JSON missing the `temperature`
  key, and a valid report — every failure case degrades to
  `{available: False, temperature: 1.0}` rather than raising.
- `test_rate_limit.py` (Sprint 8) — `enforce_rate_limit()` against a fake
  request object (stdlib `asyncio.run()`, no pytest-asyncio dependency):
  requests under the limit pass, the request that crosses it raises 429
  with a `Retry-After` header, different clients are limited
  independently, `rate_limit_per_minute <= 0` disables limiting entirely,
  and timestamps older than the 60s window are correctly forgotten.
- `test_auth.py` (Sprint 12) — `enforce_api_key()` against fake header
  values: no key configured disables auth entirely (any/no header
  accepted), a missing/empty/wrong header is rejected (401) once a key is
  configured, the correct header is accepted. Plus two real
  `/api/v1/predict` calls in `test_inference_api.py` with a real
  configured key: one rejected (401) before reaching the pipeline, one
  accepted through to real inference — proving auth doesn't break the
  happy path, not just that the dependency raises in isolation.
- `test_priority.py` — `attach_priority_to_buildings()` against synthetic
  buildings with hand-computed scores (severity alone, severity + review
  bonus, clamping at 100, no-severity-still-gets-the-bonus, every
  priority_level boundary), and that each priority_reasons list matches
  the building's own damage class and review_reasons exactly.
- `test_clustering.py` — `cluster_buildings_into_zones()` against
  synthetic building layouts: zero affected buildings, an isolated
  building, a dense group merging into one zone, distant buildings NOT
  merging, a configurable-threshold check (same buildings, different
  results), unchanged buildings included for context but not counted as
  affected, a pure-unchanged cluster discarded, unclassified buildings
  excluded even when close, zone-id ordering, hand-computed zone
  aggregate fields, deterministic results across repeated runs, and
  (Sprint 14) real DBSCAN behavior: `min_samples=1` reproduces the exact
  pre-Sprint-14 single-linkage chaining result, `min_samples > 1` flags a
  genuinely isolated building as noise (`zone_id: null`) while a mutually
  close group still forms a zone, and — the key DBSCAN-vs-naive-single-
  linkage distinction — a non-core border building that sits within range
  of two separate dense core clusters joins exactly one of them without
  merging the two clusters together.
- `test_zone_priority.py` (Sprint 13) — `apply_zone_density_bonus()`
  against synthetic buildings/zones: no bonus with fewer than 2 zones, no
  bonus when all zones have identical density, a genuinely denser zone
  gets the bonus while a sparser one doesn't, the bonus clamps at 100, a
  zone's own `priority_score`/`priority_level` are correctly recomputed
  from its (possibly now-bonused) members, and the 75th-percentile
  threshold is actually read from `DENSITY_BONUS_PERCENTILE` rather than
  hardcoded. `test_inference_api.py`'s real-inference test additionally
  asserts `density`/`dense_affected_zone`/`density_bonus`/
  `density_bonus_percentile` are present and in-range on a real response,
  and cross-checks every dense zone's member buildings carry
  `"dense_affected_zone"` in `priority_reasons` (and non-dense zones'
  members don't) — confirmed on real inference: of 8 zones produced from
  the real sample tile, 2 were flagged `dense_affected_zone: true` and 21
  buildings received the bonus.
- `test_severity.py` — `compute_severity()` and `count_buildings()`
  against synthetic masks with hand-computed expected scores, every
  LOW/MODERATE/HIGH/CRITICAL label boundary, the disagreeing-pixel
  exclusion rule, and the connected-component area filter.
- `test_report.py` — real PDF generation from a real `PredictResponse`
  (valid `%PDF`/`%%EOF` bytes, non-trivial size), a malformed-image-data
  rejection case, and the `/api/v1/report` endpoint end to end (valid
  body → 200 + PDF, invalid body → 422). (Sprint 16) the priority-ranking
  helper is verified sorted-descending and correctly truncated against
  the real building list (not merely "3 sorted buildings" - the actual
  top 3 by score), and `generate_report_pdf()` is confirmed to degrade
  gracefully (still produces a valid PDF, no crash) when
  `building_assessment`/`zone_assessment` are unavailable or legitimately
  empty (zero buildings/zero zones) - the latter specifically guards the
  mean-confidence calculation against a real division-by-zero. Verified
  by directly reading the generated PDF's real page content (via
  real-checkpoint inference) during Sprint 16 development, confirming
  the Triage Overview/Building Priority Summary/Affected Zones sections
  render the correct real numbers, matching the frontend dashboard.

**CI** (`.github/workflows/tests.yml`): runs on every push/PR — an
import-sanity check (the FastAPI app must import cleanly with neither
checkpoints nor dataset present) followed by the full `pytest` suite,
which gracefully reports as skipped rather than failed on a runner
without `checkpoints/`/`data/raw/` provisioned (see "Known limitations").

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
- **Change regions** (`change_analysis.regions`) are also connected
  components of the detected building area, not building instances — the
  same dense/touching-building undercount above applies, and region
  boundaries/counts inherit Stage 2's minor/major-damage weakness above.
  A region's `dominant_class` breaks ties toward the more severe class by
  design (documented in `change_regions.py`), not a measured property.
- **Buildings** (`building_assessment.buildings`) are a further connected-
  component approximation on top of regions, not true building-instance
  segmentation — see "Building-Level Damage Assessment" above for exactly
  what they can and cannot distinguish. Two adjacent, touching buildings
  that share the same damage status still merge into one record. Large
  regions with scattered Stage 1/Stage 2 disagreement can fragment into
  many small `unclassified`-status buildings (observed on real xBD tiles
  during Sprint 2 verification) — these are genuine per-pixel disagreement
  pockets, not noise filtering, but they do mean `building_count` can look
  large relative to what a human would call "one building."
- **Raw `confidence` (used for confidence_level/review_required/
  priority_score) is still uncalibrated by design** — see "Confidence &
  Uncertainty" above. Sprint 7 adds a separate `calibrated_confidence`
  field (see "Model Calibration") but deliberately does NOT retrofit it
  into any triage decision, to avoid silently changing review/priority
  behavior clients may already depend on.
- **Temperature scaling only partially closes the calibration gap** — the
  fitted T=1.13 reduced ECE from 0.068 to 0.043 (a real, measured ~37%
  improvement), not to zero. `calibrated_confidence` is a better estimate
  of true probability-of-correctness than raw `confidence`, not a
  statistically perfect one — treat it as "meaningfully better calibrated,"
  not "now a guaranteed N% chance of being correct."
- **Calibration is fit once, offline, against the fixed validation
  split** — `docs/calibration_report.json` is not recomputed per request;
  if the checkpoint is retrained or replaced, `calibrate_confidence.py`
  must be re-run manually to keep the temperature (and its
  building-detection-area free of NaN/Inf) meaningful for that specific
  checkpoint. A stale report is silently plausible-looking (still a valid
  positive number) — there is no automatic staleness check against the
  currently loaded checkpoint's own hash/epoch beyond the fact that
  `stage2_epoch` is echoed in the report for a human to compare.
- **`review_required` can flag most or nearly all buildings on a hard
  tile** — during Sprint 3 verification, a hurricane tile with heavy
  Stage 1/Stage 2 disagreement and many minor-damage pixels (the model's
  weakest class) flagged 249/251 buildings, mostly `stage_disagreement`
  and `low_confidence`; an easier wildfire tile flagged only 26/53. This
  is the intended behavior — the flag reflects genuinely low measured
  reliability on hard inputs, not a bug — but it means the flag is most
  useful as a *relative* triage signal within one analysis (sort by
  confidence, filter to HIGH) rather than an absolute "safe vs. unsafe"
  count across different images.
- The `alternative_class` field is the *mode* of each pixel's runner-up
  class within a building, not a probability-mass-weighted ranking — a
  cheap, honest proxy, not an exact aggregate.
- **`priority_score` inherits every limitation above** — it's built
  directly on `severity_score` (weak on minor/major-damage) and
  `review_required` (can over-flag on hard tiles), so a CRITICAL priority
  building deserves the same scrutiny as any other model output here, not
  blind trust.
- **Affected zones are pixel-space clusters, not real neighborhoods** —
  with no geographic resolution for uploaded images, `cluster_distance_px`
  is a raw pixel distance; the same threshold means a very different
  real-world radius depending on image resolution/zoom, and single-linkage
  clustering can chain distant buildings together through intermediate
  ones (documented in "Priority Scoring & Spatial Clustering" above).
  Zones are explicitly **not** official administrative or evacuation
  boundaries.
- **Zone `priority_score` uses the MAX of its members**, not a weighted
  or population-adjusted score — a zone with one CRITICAL building and
  twenty LOW ones still shows CRITICAL, by design (a responder should see
  the worst case, not an average that could hide it), but this means zone
  priority doesn't reflect "how many" buildings are bad, only "how bad is
  the worst one" — `affected_building_count`/`severe_building_count` are
  there for that separate question.
- **Zone noise filtering (Sprint 14, `min_samples > 1`) can leave a
  genuinely damaged building with `zone_id: null`** — a real DBSCAN noise
  point is still a real detected building with its own `priority_score`/
  `priority_reasons` in `building_assessment.buildings`, it's simply not
  dense enough to belong to any zone at the requested `min_samples`; it
  does not disappear from the response, and does not receive the
  zone-density bonus (Sprint 13) since it has no zone. At the default
  `min_samples=1` this never happens (every point is core — see "Spatial
  Clustering" above).
- **Zone `density` (Sprint 13) is buildings-per-pixel², not a real-world
  density** — same missing-geographic-resolution limitation as the zones
  themselves, and it is only ever a *relative* comparison among the zones
  in one response; there is no cross-image "typical density" baseline
  (see "Zone-density priority bonus (Sprint 13)" above). `dense_affected_zone`
  can be `false` for every zone on a given response (fewer than 2 zones,
  or all zones equally dense) — that's the correct, honest result, not a bug.
- **The Interactive Operational Map is image-space, not real-world
  geospatial mapping** — see "Interactive Operational Map" above for the
  full explanation. It plots pixel `bbox`/`centroid` coordinates already
  present in the API response; it does not add, infer, or display any
  latitude/longitude, distance-in-meters, or tile-based geography, because
  this pipeline has no geographic resolution for uploaded images to base
  such a claim on.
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
- The frontend's backend-status indicator polls `/health` every 20s
  (Sprint 6) rather than only once on load, and forces an immediate
  re-check on tab refocus (`visibilitychange`) — but between polls the
  indicator can still lag reality for up to that interval; any actual
  analysis attempt still surfaces a clear "Could not reach the backend"
  error immediately regardless of the indicator's current state. Polling
  pauses while the tab is hidden/backgrounded to avoid wasted requests.
- CORS defaults to permissive (`*`) for local/dev use; credentials are
  disabled since none are used.
- **CI** (`.github/workflows/tests.yml`, Sprint 0/6) runs an import-sanity
  check and the full `pytest` suite on every push/PR — but since neither
  the trained checkpoints nor the xBD dataset are committed to this repo
  (see "Dataset"/"Installation"), every test under `tests/` is skipped on
  a stock hosted runner (verified passing, not failed); the import-sanity
  step alone still catches syntax/import regressions on every run.
  Provisioning `checkpoints/` and `data/raw/` on a self-hosted runner (or
  via a private cache/secret step) would exercise the full suite for real.
- **No user accounts or database** — intentionally out of scope for this
  prototype pass. Sprint 12 adds a single shared API key (see
  "Deployment") — real access control ("don't let anyone who finds the
  URL call this"), but not multi-tenant auth: everyone with the key has
  identical, full access, there's no per-user identity, permission level,
  or audit trail. Disabled by default, so an un-configured deployment is
  exactly as open as before Sprint 12.
- **Rate limiting is per-process, in-memory, not distributed** (Sprint 8,
  `src/api/rate_limit.py`) — correct for the single-process deployment
  this project documents (local run or one Docker container), but a
  multi-worker/multi-replica deployment would need a shared store (e.g.
  Redis) instead, since each process would otherwise track its own
  independent counter and the effective limit would multiply by the
  number of processes. Also trivially bypassable by an attacker who
  rotates source IPs — a real public deployment would want this alongside
  authentication, not instead of it.
- **The Docker image was reviewed, not executed** — no Docker daemon was
  available in the environment this was built in, so `Dockerfile`/
  `docker-compose.yml` were written and checked for correctness but never
  actually run through `docker build`. The `uvicorn` invocation itself is
  the exact command already exercised by every local run throughout this
  project.
- No git repository has been initialized for this project yet.

## Disclaimer

TerraShield AI is a research prototype. All predictions — building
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
- True building-instance segmentation (e.g. Mask R-CNN-style, or trained
  against xBD's building polygon labels) — `building_assessment.buildings`
  (Sprint 2) is a connected-component approximation, not real instance
  detection; see "Building-Level Damage Assessment" for exactly what that
  does and doesn't distinguish today.
- ~~Calibrated confidence~~ — **done, Sprint 7** (temperature scaling, see
  "Model Calibration"). Deep ensembles or MC-dropout would go further
  still (genuine predictive uncertainty from multiple stochastic forward
  passes), at the cost of multiple forward passes per request — not
  attempted, since it's new inference-time behavior beyond a post-hoc
  calibration fit.
- ~~CI pipeline running the existing `tests/` suite automatically~~ —
  **done, Sprint 0/6** (`.github/workflows/tests.yml`).
- ~~Live backend-health polling in the frontend~~ — **done, Sprint 6**.
- ~~Containerized deployment~~, ~~rate-limiting~~, and ~~authentication~~
  — **done, Sprints 8 and 12** (see "Deployment"). Sprint 12's auth is a
  single shared API key, disabled by default — real access control for a
  self-hosted single-tenant deployment, not multi-user accounts (this
  project still has none — see "Known limitations").
- A real map-based UI using actual geospatial coordinates (this pipeline
  currently has no geographic resolution for uploaded images) — Sprint 4's
  `AffectedZone.bbox`/`centroid` and `BuildingInstance.bbox`/`zone_id`
  are already shaped to plug into that map directly once it exists.
- ~~Density-based clustering with a real noise/outlier concept (true
  DBSCAN minPts)~~ — **done, Sprint 14** (`src/inference/clustering.py`)
  — opt-in via the `min_samples` form field (default 1, the exact
  backward-compatible single-linkage behavior); see "Spatial Clustering"
  above. Geographic-distance-aware clustering once real coordinates exist
  remains future work — this pipeline still has no geographic resolution
  for uploaded images.
- ~~Priority scoring informed by zone-level context (e.g. a small,
  explicit bonus for buildings in unusually dense affected zones)~~ —
  **done, Sprint 13** (`src/inference/zone_priority.py`) — a +5 bonus for
  buildings in a zone at/above the 75th-percentile density among that
  response's own zones, applied as a strictly one-directional second pass
  after clustering so it stays acyclic rather than reintroducing the
  circular buildings↔zones dependency Sprint 4 originally ruled out; see
  "Zone-density priority bonus (Sprint 13)" for the full reasoning.
