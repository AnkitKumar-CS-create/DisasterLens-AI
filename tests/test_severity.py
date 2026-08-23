"""Unit tests for inference/severity.py - pure numpy/OpenCV, no model/API
involved. Expected values are hand-computed from SEVERITY_WEIGHTS /
SEVERITY_LEVEL_THRESHOLDS, not approximated."""

import numpy as np
import pytest

from inference.severity import (
    SEVERITY_LEVEL_THRESHOLDS,
    SEVERITY_WEIGHTS,
    _severity_label,
    compute_severity,
    count_buildings,
)


def test_no_classified_pixels_is_unavailable():
    building_mask = np.zeros((10, 10), dtype=np.uint8)
    damage_mask = np.zeros((10, 10), dtype=np.uint8)

    result = compute_severity(building_mask, damage_mask)

    assert result["available"] is False
    assert result["severity_score"] is None
    assert result["severity_label"] == "N/A"


def test_known_weighted_average_score():
    # 4 building pixels: 1 no-damage (weight 0), 1 minor (25), 1 major (65),
    # 1 destroyed (100) -> mean = (0+25+65+100)/4 = 47.5
    building_mask = np.ones((1, 4), dtype=np.uint8)
    damage_mask = np.array([[1, 2, 3, 4]], dtype=np.uint8)

    result = compute_severity(building_mask, damage_mask)

    assert result["available"] is True
    assert result["classified_building_pixels"] == 4
    assert result["severity_score"] == pytest.approx(47.5)
    assert result["severity_label"] == _severity_label(47.5)
    assert result["weights"]["minor-damage"] == SEVERITY_WEIGHTS[2]
    assert result["level_thresholds"] == SEVERITY_LEVEL_THRESHOLDS


def test_disagreeing_pixels_excluded_from_score():
    # Stage 1 says building, Stage 2 says background (class 0) - must be
    # excluded from both numerator and denominator, not scored as 0.
    building_mask = np.ones((1, 2), dtype=np.uint8)
    damage_mask = np.array([[0, 1]], dtype=np.uint8)  # 1 unclassified, 1 no-damage

    result = compute_severity(building_mask, damage_mask)

    assert result["available"] is True
    assert result["classified_building_pixels"] == 1
    assert result["severity_score"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "score,expected_label",
    [(0, "LOW"), (24.9, "LOW"), (25, "MODERATE"), (49.9, "MODERATE"), (50, "HIGH"), (74.9, "HIGH"), (75, "CRITICAL"), (100, "CRITICAL")],
)
def test_severity_label_boundaries(score, expected_label):
    assert _severity_label(score) == expected_label


def test_count_buildings_filters_small_components():
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[0:5, 0:5] = 1  # 25px component - counts
    mask[10, 10] = 1  # 1px component - below MIN_BUILDING_COMPONENT_AREA, filtered

    assert count_buildings(mask) == 1


def test_count_buildings_empty_mask():
    assert count_buildings(np.zeros((10, 10), dtype=np.uint8)) == 0


def test_shape_mismatch_raises_value_error():
    with pytest.raises(ValueError):
        compute_severity(np.zeros((4, 4), dtype=np.uint8), np.zeros((5, 5), dtype=np.uint8))
