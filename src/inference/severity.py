"""Disaster severity scoring, derived entirely from the existing Stage 1
building_mask and Stage 2 damage_mask - no new model inference. Pure numpy
+ OpenCV (already a project dependency), independently testable, called
from api/service.py. Mirrors the resilience/documentation pattern of
src/inference/change_analysis.py.

THIS IS NOT AN OFFICIAL DISASTER-RISK RATING. See SEVERITY_WEIGHTS and
SEVERITY_LEVEL_THRESHOLDS below for the exact, deterministic formula.
"""

import cv2
import numpy as np

# Deterministic per-class severity weights (0-100 scale). Front-loaded gap
# between minor (25) and major (65) reflects that "major" damage implies
# significant structural harm, not just a linear step up from "minor" -
# consistent with how these four classes are defined in the underlying
# xBD damage taxonomy this model was trained on. no-damage is excluded
# from the mapping (implicitly 0, i.e. undamaged) via class index 1.
SEVERITY_WEIGHTS = {
    1: 0,  # no-damage
    2: 25,  # minor-damage
    3: 65,  # major-damage
    4: 100,  # destroyed
}

# Evenly-spaced quartile thresholds on the resulting 0-100 score.
SEVERITY_LEVEL_THRESHOLDS = {"LOW": 25, "MODERATE": 50, "HIGH": 75}  # CRITICAL is >= HIGH

# Minimum connected-component pixel area to count as one "building" in the
# buildings_detected estimate, filtering degenerate single/few-pixel noise
# specks from the binary mask. A heuristic, not a scientifically tuned
# value - documented here rather than left implicit.
MIN_BUILDING_COMPONENT_AREA = 15


def _severity_label(score: float) -> str:
    if score < SEVERITY_LEVEL_THRESHOLDS["LOW"]:
        return "LOW"
    if score < SEVERITY_LEVEL_THRESHOLDS["MODERATE"]:
        return "MODERATE"
    if score < SEVERITY_LEVEL_THRESHOLDS["HIGH"]:
        return "HIGH"
    return "CRITICAL"


def count_buildings(building_mask: np.ndarray, min_area: int = MIN_BUILDING_COMPONENT_AREA) -> int:
    """Naive connected-components count on the binary building mask.

    This is NOT true instance segmentation: touching or overlapping
    buildings in dense rows will merge into a single connected component
    and be undercounted. It's a deterministic, transparent estimate from
    the existing Stage 1 output, not a building-instance detector.
    """
    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        building_mask.astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return 0
    areas = stats[1:, cv2.CC_STAT_AREA]  # skip label 0 (background)
    return int((areas >= min_area).sum())


def compute_severity(building_mask: np.ndarray, damage_mask: np.ndarray) -> dict:
    """building_mask: (H,W) uint8 in {0,1}. damage_mask: (H,W) uint8 in {0..4}.

    The severity score is the SEVERITY_WEIGHTS-weighted average over
    classified building pixels only: building_mask==1 AND damage_mask in
    {1,2,3,4} (i.e. Stage 2 assigned an actual damage class). Pixels where
    Stage 1 says "building" but Stage 2 says "background" (the two heads
    disagreeing - see change_analysis.py's unclassified_building_pixels)
    are excluded from both the numerator and denominator rather than
    assigned a fabricated weight.
    """
    if building_mask.shape != damage_mask.shape:
        raise ValueError(
            f"building_mask shape {building_mask.shape} != damage_mask shape {damage_mask.shape}"
        )

    building_bool = building_mask == 1
    buildings_detected = count_buildings(building_mask)

    class_pixel_counts = {}
    classified_pixels = 0
    weighted_sum = 0
    for cls, weight in SEVERITY_WEIGHTS.items():
        n = int((building_bool & (damage_mask == cls)).sum())
        class_pixel_counts[cls] = n
        classified_pixels += n
        weighted_sum += n * weight

    if classified_pixels == 0:
        return {
            "available": False,
            "message": "No classified building damage pixels were found for this pair, "
            "so a severity score cannot be computed.",
            "severity_score": None,
            "severity_label": "N/A",
            "buildings_detected": buildings_detected,
            "classified_building_pixels": 0,
            "weights": {"no-damage": 0, "minor-damage": 25, "major-damage": 65, "destroyed": 100},
            "level_thresholds": dict(SEVERITY_LEVEL_THRESHOLDS),
        }

    score = weighted_sum / classified_pixels

    return {
        "available": True,
        "message": None,
        "severity_score": round(score, 1),
        "severity_label": _severity_label(score),
        "buildings_detected": buildings_detected,
        "classified_building_pixels": classified_pixels,
        "weights": {"no-damage": 0, "minor-damage": 25, "major-damage": 65, "destroyed": 100},
        "level_thresholds": dict(SEVERITY_LEVEL_THRESHOLDS),
    }
