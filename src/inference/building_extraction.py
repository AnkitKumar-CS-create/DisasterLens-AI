"""Building-level damage assessment (Sprint 2), built entirely on Sprint 1's
change-region machinery - no new model inference, no new preprocessing.

WHAT THIS DOES AND DOES NOT REPRESENT (read before trusting a building_id):
Stage 1 (building localization) produces a per-pixel BINARY building mask -
it has no notion of "building #3 vs building #4" the way a real instance-
segmentation model (e.g. Mask R-CNN) would. xBD's *training* labels do
carry individual building polygons (see docs/data_audit_report.md -
162,787 building features across the training archive), but that ground
truth exists only for the fixed training set; it is never available for
arbitrary pre/post image pairs uploaded through the live API, which is the
only input this module ever sees. So a "building" here is a connected-
component candidate, same as change_regions.py's `buildings_detected`-style
approximation - not true building-instance segmentation. Touching/
overlapping buildings that are pixel-connected AND share the same damage
status are still counted as one building.

WHAT SPRINT 2 ADDS BEYOND A REGION: a change region (change_regions.py) is
one connected component of the WHOLE detected building area, regardless of
damage status - a row of five pixel-connected houses where three are
damaged and two are not is reported as a single region with a blended,
majority-vote damage class. This module sub-divides each region's own
pixel footprint by damage status (unchanged / affected / unclassified)
BEFORE running a second connected-components pass within each status
group - so that same row of five houses becomes (at least) two buildings:
a damaged sub-cluster and an undamaged sub-cluster, each internally
status-homogeneous. This is a real refinement (not a rename of
ChangeRegion): it only ever splits where the model's OWN per-pixel damage
classification already disagrees within a component - never a fabricated
or interpolated boundary - and it is still bounded by the same
connected-component limitation above (two adjacent, touching buildings
that share the same damage status still merge into one record).

BUILDING-TO-REGION ASSOCIATION: every building's pixels are a strict
subset of exactly one region's pixels (regions are computed first, at
coarser/equal granularity; buildings are extracted from within a single
region's footprint at a time) - so a building can never span more than one
region, by construction. `region_id` reproduces the exact same region-id
numbering change_regions.extract_change_regions() assigns (area-descending
sort over the same deterministic connected-components labeling), verified
by test_building_extraction.py's region-id-consistency test, so a client
can cross-reference `change_analysis.regions[region_id - 1]` against a
building's `region_id` directly.
"""

import cv2
import numpy as np

from inference.change_analysis import _bucket_change_level
from inference.change_regions import DAMAGE_CLASS_NAMES, _label_building_components
from inference.severity import MIN_BUILDING_COMPONENT_AREA, SEVERITY_WEIGHTS

# The finer-grained counterpart of change_regions.REGION_STATUS_BY_DOMINANT_CLASS:
# instead of "given a dominant class, what status is that", this is "which
# damage classes make up each status group", used to partition a region's
# pixels by status before sub-clustering.
STATUS_GROUPS = {
    "unchanged": (1,),
    "affected": (2, 3, 4),
    "unclassified": (0,),
}


def _region_id_by_raw_label(building_mask: np.ndarray, min_area: int):
    """Reproduces exactly the label -> region_id renumbering
    change_regions.extract_change_regions() applies (stable sort by area
    descending over the same deterministic labeling, then 1..N), so
    buildings extracted here can be tagged with the SAME region_id values
    already returned to API clients in ChangeAnalysis.regions - without
    importing or duplicating change_regions.py's per-region statistics math.
    """
    num_labels, labels, stats, _centroids = _label_building_components(building_mask)
    kept = []
    for raw_label in range(1, num_labels):
        area = int(stats[raw_label, cv2.CC_STAT_AREA])
        if area >= min_area:
            kept.append((area, raw_label))
    kept.sort(key=lambda x: x[0], reverse=True)
    region_id_by_raw_label = {raw_label: i for i, (_area, raw_label) in enumerate(kept, start=1)}
    return labels, stats, region_id_by_raw_label


def extract_buildings(
    building_mask: np.ndarray,
    damage_mask: np.ndarray,
    min_area: int = MIN_BUILDING_COMPONENT_AREA,
) -> list[dict]:
    """building_mask: (H,W) uint8 in {0,1}. damage_mask: (H,W) uint8 in {0..4}.

    Returns one dict per status-homogeneous sub-component (see module
    docstring), sorted by area descending, each with:
      - building_id: 1-based, reassigned after the final sort.
      - region_id: the change_analysis.regions entry this building's
        pixels came from (see _region_id_by_raw_label above).
      - bbox: [x, y, width, height] in pixels, original image resolution.
      - area: building area in pixels.
      - class_pixel_counts: per-damage-class pixel count within the building.
      - damage_class: the damage class name with the most pixels in the
        building (ties favor the more severe class, same rule as
        change_regions.py, for the same triage-safety reason).
      - status: unchanged / affected / unclassified - by construction,
        every pixel in one building shares this status.
      - affected_fraction: fraction of pixels in {2,3,4} - trivially 0.0 or
        1.0 for most buildings since status-partitioning already made them
        homogeneous; kept for API consistency with ChangeRegion.
      - change_level: LOW/MODERATE/HIGH bucket of affected_fraction, same
        thresholds as ChangeRegion - expect near-total correlation with
        `status` at this granularity (unchanged/unclassified -> LOW,
        affected -> HIGH), which is an honest consequence of the
        status-first partitioning above, not a separate signal.
      - severity_score: 0-100 weighted average via severity.py's
        SEVERITY_WEIGHTS over this building's classified pixels, None if
        none are classified (pure "unclassified"-status buildings).

    Components smaller than min_area are dropped, same threshold and
    rationale as change_regions.py and severity.py's buildings_detected.

    Raises ValueError on shape mismatch, matching the rest of this pipeline.
    """
    if building_mask.shape != damage_mask.shape:
        raise ValueError(
            f"building_mask shape {building_mask.shape} != damage_mask shape {damage_mask.shape}"
        )

    region_labels, region_stats, region_id_by_raw_label = _region_id_by_raw_label(
        building_mask, min_area
    )

    buildings = []
    for raw_label, region_id in region_id_by_raw_label.items():
        x = int(region_stats[raw_label, cv2.CC_STAT_LEFT])
        y = int(region_stats[raw_label, cv2.CC_STAT_TOP])
        w = int(region_stats[raw_label, cv2.CC_STAT_WIDTH])
        h = int(region_stats[raw_label, cv2.CC_STAT_HEIGHT])

        # Crop to this region's own bounding box before the extra
        # connected-components passes below - a component's bbox can never
        # cut off any of its own pixels, and this keeps each extra cv2 call
        # cheap (local to one region) instead of re-scanning the full image
        # once per region per status group.
        crop_region_labels = region_labels[y : y + h, x : x + w]
        crop_damage = damage_mask[y : y + h, x : x + w]
        region_pixel_mask = crop_region_labels == raw_label

        for status, damage_classes in STATUS_GROUPS.items():
            status_pixel_mask = region_pixel_mask & np.isin(crop_damage, damage_classes)
            if not status_pixel_mask.any():
                continue

            sub_num_labels, sub_labels, sub_stats, _c = cv2.connectedComponentsWithStats(
                status_pixel_mask.astype(np.uint8), connectivity=8
            )
            for sub_label in range(1, sub_num_labels):
                sub_area = int(sub_stats[sub_label, cv2.CC_STAT_AREA])
                if sub_area < min_area:
                    continue

                comp_mask = sub_labels == sub_label
                comp_damage = crop_damage[comp_mask]
                class_pixel_counts = {
                    DAMAGE_CLASS_NAMES[c]: int((comp_damage == c).sum()) for c in range(5)
                }
                dominant_idx = max(
                    range(5), key=lambda c: (class_pixel_counts[DAMAGE_CLASS_NAMES[c]], c)
                )
                affected_n = sum(class_pixel_counts[DAMAGE_CLASS_NAMES[c]] for c in (2, 3, 4))

                weighted_sum = sum(
                    class_pixel_counts[DAMAGE_CLASS_NAMES[c]] * wgt
                    for c, wgt in SEVERITY_WEIGHTS.items()
                )
                classified_n = sum(
                    class_pixel_counts[DAMAGE_CLASS_NAMES[c]] for c in SEVERITY_WEIGHTS
                )
                severity_score = round(weighted_sum / classified_n, 1) if classified_n else None

                sub_left = int(sub_stats[sub_label, cv2.CC_STAT_LEFT])
                sub_top = int(sub_stats[sub_label, cv2.CC_STAT_TOP])
                sub_width = int(sub_stats[sub_label, cv2.CC_STAT_WIDTH])
                sub_height = int(sub_stats[sub_label, cv2.CC_STAT_HEIGHT])

                buildings.append(
                    {
                        "region_id": region_id,
                        "bbox": [x + sub_left, y + sub_top, sub_width, sub_height],
                        "centroid": [x + sub_left + sub_width / 2.0, y + sub_top + sub_height / 2.0],
                        "area": sub_area,
                        "class_pixel_counts": class_pixel_counts,
                        "damage_class": DAMAGE_CLASS_NAMES[dominant_idx],
                        "status": status,
                        "affected_fraction": affected_n / sub_area if sub_area else 0.0,
                        "severity_score": severity_score,
                        # Internal only - the exact pixel mask for this building,
                        # cropped to its OWN bbox (matching "bbox" above, not the
                        # wider region crop comp_mask itself is sized to). Lets
                        # inference/uncertainty.py attribute per-pixel confidence
                        # to this exact building without a third connected-
                        # components pass. Popped by attach_confidence_to_buildings()
                        # before this dict is ever returned to an API caller.
                        "_pixel_mask_crop": comp_mask[
                            sub_top : sub_top + sub_height, sub_left : sub_left + sub_width
                        ].copy(),
                    }
                )

    buildings.sort(key=lambda b: b["area"], reverse=True)
    for i, b in enumerate(buildings, start=1):
        b["building_id"] = i
        b["change_level"] = _bucket_change_level(b["affected_fraction"])

    return buildings
