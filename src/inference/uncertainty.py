"""Per-pixel and per-building confidence/uncertainty signals, derived
entirely from Stage 2's existing softmax output (`damage_logits_256`,
already computed by TwoStageInferencePipeline.predict() every request and
then discarded after argmax by api/service.py) - no new model inference,
no retraining, no ensembling. Sprint 7 adds a SEPARATE, additive
`calibrated_confidence` field (temperature-scaled, see
compute_calibrated_max_prob / inference/calibrate_confidence.py) - the
raw `confidence` field below, and everything derived from it
(confidence_level, review_required, priority_score), is UNCHANGED by
Sprint 7 and remains uncalibrated, for full backward compatibility.

WHAT "CONFIDENCE" MEANS HERE: the softmax maximum class probability at
each pixel - a standard, widely-used single-forward-pass confidence proxy
- averaged over a building's pixels for BuildingInstance.confidence. This
is a genuine, measured signal (see the empirical section below), but it is
NOT a calibrated probability of correctness, and it is NOT the output of
any ensemble, MC-dropout, or Bayesian method - none of which this project
implements. Treat every confidence value as a RELATIVE RANKING signal
only ("this building's prediction was more/less confident than that
one's"), never as "there is an N% chance this building's damage class is
correct."

EMPIRICAL GROUNDING FOR THE HIGH/MEDIUM/LOW THRESHOLDS: measured directly
against the real trained Stage 2 checkpoint (checkpoints/stage2/best.pt)
over the full validation split (458 tiles, 2,210,292 true-building
pixels), comparing per-pixel argmax predictions to the ground-truth
post-disaster damage labels, bucketed by max softmax probability:

    max_prob bucket    measured pixel accuracy
    0.20 - 0.50        ~24% - 39%
    0.50 - 0.80        ~43% - 71%
    0.80 - 0.95        ~72% - 84%
    0.95 - 1.00        ~96%

The relationship is roughly monotonic (higher confidence -> higher
accuracy) but NOT well-calibrated in the statistical sense: e.g. at
confidence ~0.50 the measured accuracy is only ~43%, well below the
nominal 50% a calibrated model would imply. This is a well-known property
of raw (uncalibrated) softmax outputs. Sprint 7 (see
calibrate_confidence.py / README "Model Calibration") measures a fitted
temperature scalar that genuinely narrows this gap (ECE 0.068 -> 0.043 on
the real validation split) and exposes it as the separate
`calibrated_confidence` field - but does NOT retroactively change the
LOW/MEDIUM/HIGH cut points below, which stay defined on raw `confidence`
so review_required/priority_score behavior is unaffected by whether a
calibration report happens to be present. The LOW/MEDIUM/HIGH cut points
sit at the two points in the RAW measured curve where accuracy shifts to
a clearly different regime (~0.50 and ~0.80):

    confidence <  0.50                  -> LOW     (measured ~24-39% accurate)
    0.50 <= confidence < 0.80           -> MEDIUM   (measured ~43-71% accurate)
    confidence >= 0.80                  -> HIGH     (measured ~72-96% accurate)

These cut points were measured at PIXEL granularity. BuildingInstance.
confidence is a MEAN over a building's pixels; the same cut points are
applied to that mean as a practical, consistent choice - the bucket-
accuracy percentages above were not separately re-validated at
building-aggregate granularity (averaging reduces variance, so a
building's mean confidence will generally sit closer to the middle of
the range than an individual pixel's).

REVIEW-REQUIRED LOGIC: a building is flagged review_required=True if ANY
of the following independently hold - each is recorded by name in
review_reasons so the reason is never a black box:

  - confidence_level == "LOW"                                -> "low_confidence"
  - mean_margin < AMBIGUOUS_MARGIN_THRESHOLD (top-1 and top-2
    classes are close - the model is genuinely torn)          -> "ambiguous_margin"
  - damage_class in SEVERE_DAMAGE_CLASSES and
    confidence_level != "HIGH" (getting a severe call wrong
    has higher consequence than a minor one)                  -> "severe_damage_uncertain"
  - status == "unclassified" (Stage 1 says building, Stage 2
    says background - the two stages already disagree; this
    reuses an existing signal, not a new one)                  -> "stage_disagreement"

All thresholds are module-level constants (below), each echoed back in
BuildingAssessment's response fields for transparency, and are ordinary
Python floats a maintainer can tune without touching the extraction logic.
"""

import cv2
import numpy as np

DAMAGE_CLASS_NAMES = ["background", "no-damage", "minor-damage", "major-damage", "destroyed"]

# See "EMPIRICAL GROUNDING" above for how these were chosen.
CONFIDENCE_LEVEL_THRESHOLDS = {"LOW": 0.50, "MEDIUM": 0.80}  # confidence >= MEDIUM's value -> HIGH

# Top-1 vs top-2 softmax probability gap below which a pixel/building is
# considered "torn" between two classes - not empirically calibrated like
# the thresholds above (that would require labeled examples of genuine
# ambiguity, which the val set's hard single-label targets don't provide);
# chosen as a defensible, documented round number: a margin this small
# means the runner-up class carried at least 3/4 as much probability mass
# as the winner in the closest case (e.g. 0.45 vs 0.30 -> margin 0.15).
AMBIGUOUS_MARGIN_THRESHOLD = 0.15

# "Severe" for the purposes of the severe_damage_uncertain review reason -
# matches severity.py's SEVERITY_WEIGHTS split between minor (25) and
# major (65): major/destroyed are the two classes SEVERITY_WEIGHTS already
# treats as "significant structural harm", not a new severity judgment.
SEVERE_DAMAGE_CLASSES = frozenset({"major-damage", "destroyed"})


def confidence_level(confidence: float) -> str:
    if confidence < CONFIDENCE_LEVEL_THRESHOLDS["LOW"]:
        return "LOW"
    if confidence < CONFIDENCE_LEVEL_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    return "HIGH"


def compute_pixel_uncertainty(damage_logits: np.ndarray) -> dict:
    """damage_logits: (5, H, W) raw Stage 2 logits, at whatever resolution
    they were produced (256x256 internally, before the discrete damage
    mask is resized back up - see pipeline.py). Pure numpy softmax; the
    caller has already moved the tensor off the GPU/MPS device.

    Returns a dict of (H, W) numpy arrays:
      - max_prob: softmax probability of the winning (argmax) class.
      - margin: max_prob minus the second-highest class's probability.
      - entropy: Shannon entropy of the full 5-class distribution,
        normalized to [0, 1] by dividing by log(5) (uniform = 1.0).
      - top2_class_idx: the class index with the second-highest
        probability at that pixel (used for the building-level
        `alternative_class` field - see attach_confidence_to_buildings).
    """
    logits = damage_logits.astype(np.float64)
    shifted = logits - logits.max(axis=0, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=0, keepdims=True)  # (5, H, W)

    order = np.argsort(probs, axis=0)  # ascending along the class axis
    sorted_probs = np.take_along_axis(probs, order, axis=0)
    max_prob = sorted_probs[-1]
    second_prob = sorted_probs[-2]
    top2_class_idx = order[-2]

    eps = 1e-12
    entropy = -(probs * np.log(probs + eps)).sum(axis=0) / np.log(5)

    return {
        "max_prob": max_prob,
        "margin": max_prob - second_prob,
        "entropy": np.clip(entropy, 0.0, 1.0),
        "top2_class_idx": top2_class_idx,
    }


def compute_calibrated_max_prob(damage_logits: np.ndarray, temperature: float) -> np.ndarray:
    """Sprint 7: temperature-scaled softmax max-class-probability - divides
    logits by `temperature` before softmax, exactly the post-hoc
    calibration procedure `inference/calibrate_confidence.py` fits against
    the real validation split (see README "Model Calibration"). Dividing
    all logits by a positive scalar cannot change the argmax, so this never
    changes which class is predicted - only how confident that prediction
    is reported as being. temperature=1.0 reproduces the raw max_prob from
    compute_pixel_uncertainty exactly.

    damage_logits: (5, H, W). Returns (H, W).
    """
    logits = damage_logits.astype(np.float64) / temperature
    shifted = logits - logits.max(axis=0, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=0, keepdims=True)
    return probs.max(axis=0)


def resize_pixel_uncertainty(pixel_uncertainty: dict, orig_h: int, orig_w: int) -> dict:
    """Nearest-neighbor resize of every array in compute_pixel_uncertainty's
    output up to (orig_h, orig_w) - matching exactly how building_mask/
    damage_mask are already resized in pipeline.py, so every uncertainty
    pixel stays aligned with the discrete class-mask pixel it was computed
    from (bilinear would blend confidence values across a class boundary,
    which is meaningless the same way it would be for the class index
    itself).
    """
    resized = {}
    for key, arr in pixel_uncertainty.items():
        resized[key] = cv2.resize(
            arr.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
        )
    return resized


def attach_confidence_to_buildings(
    buildings: list[dict], pixel_uncertainty: dict, calibrated_max_prob: np.ndarray | None = None
) -> list[dict]:
    """Mutates and returns `buildings` (as produced by
    inference.building_extraction.extract_buildings with pixel-mask
    attribution enabled), adding confidence/uncertainty/review fields to
    each dict. `pixel_uncertainty` must already be at the same resolution
    as the buildings' bboxes (i.e. already passed through
    resize_pixel_uncertainty above).

    `calibrated_max_prob` (Sprint 7, optional): a (H, W) array from
    compute_calibrated_max_prob, at the same resolution as the buildings'
    bboxes. When omitted (the default - e.g. no calibration report was
    found at startup), `calibrated_confidence` is set equal to the raw
    `confidence`, consistent with temperature=1.0 meaning "no calibration
    effect". confidence/confidence_level/review_required/priority_score
    are computed from raw `confidence` only, in both cases - calibration
    only ever changes calibrated_confidence, never triage/review decisions.

    Each building dict must carry a `_pixel_mask_crop` key (a boolean
    array cropped to the building's own bbox, identifying exactly which
    pixels within that bbox are this building's) - set internally by
    extract_buildings() and popped here before returning, so it never
    leaks into the API response.
    """
    max_prob = pixel_uncertainty["max_prob"]
    margin = pixel_uncertainty["margin"]
    entropy = pixel_uncertainty["entropy"]
    top2_idx = pixel_uncertainty["top2_class_idx"]

    for b in buildings:
        x, y, w, h = b["bbox"]
        pixel_mask = b.pop("_pixel_mask_crop")

        crop_conf = max_prob[y : y + h, x : x + w][pixel_mask]
        crop_margin = margin[y : y + h, x : x + w][pixel_mask]
        crop_entropy = entropy[y : y + h, x : x + w][pixel_mask]
        crop_top2 = top2_idx[y : y + h, x : x + w][pixel_mask].astype(np.int64)

        # Round FIRST, then classify from the rounded values - so the
        # exposed fields and the review decision derived from them can
        # never disagree at a rounding boundary (e.g. a raw margin of
        # 0.1499949 must not display as "0.150" while still being called
        # "< 0.15 -> ambiguous").
        confidence = round(float(crop_conf.mean()), 3)
        mean_margin = round(float(crop_margin.mean()), 3)
        mean_entropy = round(float(crop_entropy.mean()), 3)
        level = confidence_level(confidence)

        # Mode of the per-pixel runner-up class - "when this building's
        # pixels weren't voting for its own damage_class, which class did
        # they vote for most often instead". A cheap, honest proxy for a
        # probability-mass-weighted alternative, not a claim of the exact
        # aggregate probability ranking - documented as such in the schema.
        counts = np.bincount(crop_top2, minlength=5)
        alternative_idx = int(counts.argmax())
        alternative_class = DAMAGE_CLASS_NAMES[alternative_idx]

        reasons = []
        if level == "LOW":
            reasons.append("low_confidence")
        if mean_margin < AMBIGUOUS_MARGIN_THRESHOLD:
            reasons.append("ambiguous_margin")
        if b["damage_class"] in SEVERE_DAMAGE_CLASSES and level != "HIGH":
            reasons.append("severe_damage_uncertain")
        if b["status"] == "unclassified":
            reasons.append("stage_disagreement")

        if calibrated_max_prob is not None:
            crop_cal = calibrated_max_prob[y : y + h, x : x + w][pixel_mask]
            calibrated_confidence = round(float(crop_cal.mean()), 3)
        else:
            calibrated_confidence = confidence

        b["confidence"] = confidence
        b["calibrated_confidence"] = calibrated_confidence
        b["confidence_level"] = level
        b["mean_margin"] = mean_margin
        b["mean_entropy"] = mean_entropy
        b["alternative_class"] = alternative_class
        b["review_required"] = len(reasons) > 0
        b["review_reasons"] = reasons

    return buildings
