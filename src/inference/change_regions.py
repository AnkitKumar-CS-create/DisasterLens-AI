"""Discrete spatial change regions, derived entirely from the two existing
model outputs (Stage 1 building_mask, Stage 2 damage_mask) - no new model
inference, no new inputs. Pure numpy/OpenCV, independently testable, called
from inference/change_analysis.py.

Extends change_analysis.py's whole-image pixel bucketing (unchanged /
affected / unclassified, one aggregate percentage) down to individual
connected components of the detected building area, so a change map can
show discrete, inspectable regions instead of only one flat statistic.

Sprint 1 scope only: this identifies WHERE distinct regions of building
area are and what changed within each one (area, bounding box, per-class
pixel breakdown, dominant status, a per-region severity score reusing
inference/severity.py's existing weighting formula). It does NOT attempt
building-instance identity, confidence, or priority scoring - those are
separate, later sprints (building-level assessment, uncertainty, and
priority/clustering respectively) that will consume this region data,
not duplicate it.
"""

import cv2
import numpy as np

from inference.severity import MIN_BUILDING_COMPONENT_AREA, SEVERITY_WEIGHTS

DAMAGE_CLASS_NAMES = ["background", "no-damage", "minor-damage", "major-damage", "destroyed"]

# A region's "status" is derived from its dominant damage class: which
# side of change_analysis.py's unchanged/affected/unclassified split the
# majority of the region's pixels fall into.
REGION_STATUS_BY_DOMINANT_CLASS = {
    0: "unclassified",  # Stage 1 says building, Stage 2 says background
    1: "unchanged",
    2: "affected",
    3: "affected",
    4: "affected",
}


def _label_building_components(building_mask: np.ndarray):
    """Shared cv2.connectedComponentsWithStats call over building_mask==1 -
    factored out so Sprint 2's building_extraction.py can reuse the exact
    same labeling primitive instead of duplicating this call, while still
    computing its own (finer, per-status) partition independently. Returns
    the raw (num_labels, labels, stats, centroids) tuple, pre-sort/pre-filter.
    """
    return cv2.connectedComponentsWithStats((building_mask == 1).astype(np.uint8), connectivity=8)


def extract_change_regions(
    building_mask: np.ndarray,
    damage_mask: np.ndarray,
    min_area: int = MIN_BUILDING_COMPONENT_AREA,
) -> list[dict]:
    """building_mask: (H,W) uint8 in {0,1}. damage_mask: (H,W) uint8 in {0..4}.

    Returns one dict per 8-connected component of building_mask==1 pixels,
    sorted by area descending, each with:
      - region_id: 1-based, reassigned after sorting so ids are stable and
        human-friendly (1..N by size) rather than cv2's internal label order.
      - bbox: [x, y, width, height] in pixels, at the same resolution as
        the input masks (the caller's original image resolution).
      - area: region area in pixels.
      - class_pixel_counts: per-damage-class pixel count within the region.
      - dominant_class: the damage class name with the most pixels in the
        region. Ties are broken toward the MORE severe class (higher class
        index) - for a triage tool, under-classifying a region's damage is
        the worse failure mode, so a genuine tie should not resolve toward
        "less severe" by accident.
      - status: unchanged / affected / unclassified, from
        REGION_STATUS_BY_DOMINANT_CLASS[dominant class index].
      - affected_fraction: fraction of the region's pixels in {2,3,4}.
      - severity_score: 0-100 weighted average using the same
        SEVERITY_WEIGHTS formula as inference/severity.py's whole-image
        score, computed over this region's classified pixels only (class
        0/unclassified excluded from both numerator and denominator, same
        exclusion rule as compute_severity). None if the region has zero
        classified pixels.

    Components smaller than min_area are dropped. Reuses
    severity.MIN_BUILDING_COMPONENT_AREA rather than introducing a second,
    separately-tuned "how big must a blob be to count" threshold for what
    is the same underlying question.

    Raises ValueError on shape mismatch, matching the contract of
    change_analysis.compute_change_analysis / severity.compute_severity.
    """
    if building_mask.shape != damage_mask.shape:
        raise ValueError(
            f"building_mask shape {building_mask.shape} != damage_mask shape {damage_mask.shape}"
        )

    num_labels, labels, stats, _centroids = _label_building_components(building_mask)

    regions = []
    for label_id in range(1, num_labels):  # label 0 is background, skip it
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue

        component_mask = labels == label_id
        region_damage = damage_mask[component_mask]

        class_pixel_counts = {
            DAMAGE_CLASS_NAMES[c]: int((region_damage == c).sum()) for c in range(5)
        }
        dominant_idx = max(
            range(5), key=lambda c: (class_pixel_counts[DAMAGE_CLASS_NAMES[c]], c)
        )
        affected_n = sum(class_pixel_counts[DAMAGE_CLASS_NAMES[c]] for c in (2, 3, 4))

        weighted_sum = sum(
            class_pixel_counts[DAMAGE_CLASS_NAMES[c]] * w for c, w in SEVERITY_WEIGHTS.items()
        )
        classified_n = sum(class_pixel_counts[DAMAGE_CLASS_NAMES[c]] for c in SEVERITY_WEIGHTS)
        severity_score = round(weighted_sum / classified_n, 1) if classified_n else None

        regions.append(
            {
                "region_id": label_id,
                "bbox": [
                    int(stats[label_id, cv2.CC_STAT_LEFT]),
                    int(stats[label_id, cv2.CC_STAT_TOP]),
                    int(stats[label_id, cv2.CC_STAT_WIDTH]),
                    int(stats[label_id, cv2.CC_STAT_HEIGHT]),
                ],
                "area": area,
                "class_pixel_counts": class_pixel_counts,
                "dominant_class": DAMAGE_CLASS_NAMES[dominant_idx],
                "status": REGION_STATUS_BY_DOMINANT_CLASS[dominant_idx],
                "affected_fraction": affected_n / area if area else 0.0,
                "severity_score": severity_score,
            }
        )

    regions.sort(key=lambda r: r["area"], reverse=True)
    for i, r in enumerate(regions, start=1):
        r["region_id"] = i

    return regions
