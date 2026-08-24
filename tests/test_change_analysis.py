"""Unit tests for inference/change_analysis.py - pure numpy, no model/API
involved, run against synthetic masks with known, hand-computed pixel
counts so the expected values in this file are exact, not approximate."""

import numpy as np
import pytest

from inference.change_analysis import compute_change_analysis


def test_no_building_detected_is_unavailable():
    building_mask = np.zeros((10, 10), dtype=np.uint8)
    damage_mask = np.zeros((10, 10), dtype=np.uint8)

    result = compute_change_analysis(building_mask, damage_mask)

    assert result["available"] is False
    assert result["message"]
    assert result["overall_change_level"] == "NONE"
    assert result["detected_building_pixels"] == 0


def test_typical_case_computes_exact_fractions():
    # 10x10 = 100 pixels. Building mask covers 50 pixels (rows 0-4).
    # Damage mask assigns: 25 unchanged (no-damage), 10 minor, 10 major,
    # 5 destroyed within the building area.
    building_mask = np.zeros((10, 10), dtype=np.uint8)
    building_mask[0:5, :] = 1

    damage_mask = np.zeros((10, 10), dtype=np.uint8)
    damage_mask[0:5, 0:5] = 1  # 25 px no-damage (unchanged)
    damage_mask[0:2, 5:10] = 2  # 10 px minor-damage
    damage_mask[2:4, 5:10] = 3  # 10 px major-damage
    damage_mask[4:5, 5:10] = 4  # 5 px destroyed

    result = compute_change_analysis(building_mask, damage_mask)

    assert result["available"] is True
    assert result["detected_building_pixels"] == 50
    assert result["total_pixels"] == 100
    assert result["detected_building_area_fraction"] == pytest.approx(0.5)
    assert result["unchanged_building_pixels"] == 25
    assert result["affected_building_pixels"] == 25  # 10 + 10 + 5
    assert result["unclassified_building_pixels"] == 0
    assert result["unchanged_building_fraction"] == pytest.approx(25 / 50)
    assert result["affected_building_fraction"] == pytest.approx(25 / 50)
    assert result["major_destroyed_pixels"] == 15  # 10 + 5
    assert result["major_destroyed_fraction"] == pytest.approx(15 / 50)
    assert result["total_damage_pixels"] == 25  # minor+major+destroyed, whole image
    assert result["total_damage_area_fraction"] == pytest.approx(25 / 100)
    # affected_fraction = 0.5 >= MODERATE cutoff (0.40) -> HIGH
    assert result["overall_change_level"] == "HIGH"


def test_unclassified_building_pixels_counted_separately():
    building_mask = np.ones((4, 4), dtype=np.uint8)  # 16 building pixels
    damage_mask = np.zeros((4, 4), dtype=np.uint8)  # Stage 2 says background everywhere

    result = compute_change_analysis(building_mask, damage_mask)

    assert result["available"] is True
    assert result["unclassified_building_pixels"] == 16
    assert result["unchanged_building_pixels"] == 0
    assert result["affected_building_pixels"] == 0


@pytest.mark.parametrize(
    "affected_frac,expected_level",
    [(0.05, "LOW"), (0.25, "MODERATE"), (0.75, "HIGH")],
)
def test_change_level_thresholds(affected_frac, expected_level):
    size = 100
    building_mask = np.ones((1, size), dtype=np.uint8)
    n_affected = int(round(affected_frac * size))
    damage_mask = np.ones((1, size), dtype=np.uint8)  # default: all no-damage (unchanged)
    damage_mask[0, :n_affected] = 2  # minor-damage for the affected portion

    result = compute_change_analysis(building_mask, damage_mask)
    assert result["overall_change_level"] == expected_level


def test_shape_mismatch_raises_value_error():
    with pytest.raises(ValueError):
        compute_change_analysis(np.zeros((4, 4), dtype=np.uint8), np.zeros((5, 5), dtype=np.uint8))


def test_typical_case_includes_matching_region():
    # Same synthetic setup as test_typical_case_computes_exact_fractions:
    # a single contiguous 5x10 building block, so the whole detected
    # building area is exactly one connected component, and that region's
    # stats must match the whole-image aggregate exactly (Sprint 1).
    building_mask = np.zeros((10, 10), dtype=np.uint8)
    building_mask[0:5, :] = 1

    damage_mask = np.zeros((10, 10), dtype=np.uint8)
    damage_mask[0:5, 0:5] = 1
    damage_mask[0:2, 5:10] = 2
    damage_mask[2:4, 5:10] = 3
    damage_mask[4:5, 5:10] = 4

    result = compute_change_analysis(building_mask, damage_mask)

    assert len(result["regions"]) == 1
    region = result["regions"][0]
    assert region["region_id"] == 1
    assert region["area"] == result["detected_building_pixels"] == 50
    assert region["affected_fraction"] == pytest.approx(result["affected_building_fraction"])
    assert region["change_level"] == result["overall_change_level"] == "HIGH"


def test_no_building_detected_has_empty_regions():
    building_mask = np.zeros((10, 10), dtype=np.uint8)
    damage_mask = np.zeros((10, 10), dtype=np.uint8)

    result = compute_change_analysis(building_mask, damage_mask)

    assert result["regions"] == []
