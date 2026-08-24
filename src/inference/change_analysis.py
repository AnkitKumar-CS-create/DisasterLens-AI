"""Before/after change-analysis statistics, derived entirely from the two
existing model outputs (Stage 1 building_mask, Stage 2 damage_mask) - no
new model inference, no new inputs. Pure numpy: independently testable,
called from api/service.py.

Definitions (pixel-area based - this pipeline has no geographic resolution
/ ground sample distance for either training or user-uploaded images, so
all "area" figures here are pixel counts and percentages of the detected
building area or of the whole image, never physical units):

  - "detected building area" = pixels where Stage 1's building_mask == 1
    (predicted from the pre-disaster image).
  - Within that area, Stage 2's damage_mask (predicted from the pre/post
    pair) splits pixels into: unchanged (no-damage), affected (minor +
    major + destroyed), or unclassified (Stage 2 predicted background for
    a pixel Stage 1 predicted was a building - the two heads can disagree;
    reported separately rather than silently folded into either bucket).
  - "overall_change_level" is a simple, explicitly-labeled heuristic
    bucketing of affected_building_fraction, not a validated severity
    standard.

Sprint 1 addition: alongside the whole-image aggregate above, "regions"
breaks the same detected building area into discrete connected components
(see inference/change_regions.py) so a change map can show individual,
inspectable regions instead of only one flat percentage. Each region gets
the same NONE/LOW/MODERATE/HIGH bucketing (via the same
CHANGE_LEVEL_THRESHOLDS) applied to its own affected fraction, via the
shared _bucket_change_level() helper below.
"""

import numpy as np

from inference.change_regions import extract_change_regions

CHANGE_LEVEL_THRESHOLDS = {"LOW": 0.10, "MODERATE": 0.40}  # affected_building_fraction cutoffs


def _bucket_change_level(affected_fraction: float) -> str:
    if affected_fraction < CHANGE_LEVEL_THRESHOLDS["LOW"]:
        return "LOW"
    if affected_fraction < CHANGE_LEVEL_THRESHOLDS["MODERATE"]:
        return "MODERATE"
    return "HIGH"


def compute_change_analysis(building_mask: np.ndarray, damage_mask: np.ndarray) -> dict:
    """building_mask: (H,W) uint8 in {0,1}. damage_mask: (H,W) uint8 in {0..4}.

    Returns a plain dict (see api/schemas.ChangeAnalysis for the typed
    shape). Raises ValueError only on malformed input shapes - callers
    should catch this (and any other exception) and degrade gracefully
    rather than fail the whole prediction response.
    """
    if building_mask.shape != damage_mask.shape:
        raise ValueError(
            f"building_mask shape {building_mask.shape} != damage_mask shape {damage_mask.shape}"
        )

    total_pixels = int(building_mask.size)
    building_bool = building_mask == 1
    detected_building_pixels = int(building_bool.sum())

    total_damage_pixels = int(np.isin(damage_mask, [2, 3, 4]).sum())

    if detected_building_pixels == 0:
        return {
            "available": False,
            "message": "No building area was detected in the pre-disaster image, "
            "so building-focused change statistics cannot be computed for this pair.",
            "detected_building_pixels": 0,
            "total_pixels": total_pixels,
            "detected_building_area_fraction": 0.0,
            "unchanged_building_pixels": 0,
            "affected_building_pixels": 0,
            "unclassified_building_pixels": 0,
            "unchanged_building_fraction": 0.0,
            "affected_building_fraction": 0.0,
            "major_destroyed_pixels": 0,
            "major_destroyed_fraction": 0.0,
            "total_damage_pixels": total_damage_pixels,
            "total_damage_area_fraction": total_damage_pixels / total_pixels,
            "overall_change_level": "NONE",
            "regions": [],
        }

    unchanged = int((building_bool & (damage_mask == 1)).sum())
    minor_n = int((building_bool & (damage_mask == 2)).sum())
    major_n = int((building_bool & (damage_mask == 3)).sum())
    destroyed_n = int((building_bool & (damage_mask == 4)).sum())
    unclassified = int((building_bool & (damage_mask == 0)).sum())

    affected = minor_n + major_n + destroyed_n
    major_destroyed = major_n + destroyed_n
    affected_frac = affected / detected_building_pixels
    unchanged_frac = unchanged / detected_building_pixels
    major_destroyed_frac = major_destroyed / detected_building_pixels

    level = _bucket_change_level(affected_frac)

    regions = extract_change_regions(building_mask, damage_mask)
    for region in regions:
        region["change_level"] = _bucket_change_level(region["affected_fraction"])

    return {
        "available": True,
        "message": None,
        "detected_building_pixels": detected_building_pixels,
        "total_pixels": total_pixels,
        "detected_building_area_fraction": detected_building_pixels / total_pixels,
        "unchanged_building_pixels": unchanged,
        "affected_building_pixels": affected,
        "unclassified_building_pixels": unclassified,
        "unchanged_building_fraction": unchanged_frac,
        "affected_building_fraction": affected_frac,
        "major_destroyed_pixels": major_destroyed,
        "major_destroyed_fraction": major_destroyed_frac,
        "total_damage_pixels": total_damage_pixels,
        "total_damage_area_fraction": total_damage_pixels / total_pixels,
        "overall_change_level": level,
        "regions": regions,
    }
