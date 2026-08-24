"""Unit tests for inference/change_regions.py - pure numpy/OpenCV, no
model/API involved, run against synthetic masks with known, hand-computed
expected values (same style as test_change_analysis.py / test_severity.py)."""

import numpy as np
import pytest

from inference.change_regions import extract_change_regions


def test_single_region_basic_stats():
    # 10x10 image. Building mask covers a single 4x5 block (rows 0-3,
    # cols 0-4) = 20 px, one connected component.
    building_mask = np.zeros((10, 10), dtype=np.uint8)
    building_mask[0:4, 0:5] = 1

    damage_mask = np.zeros((10, 10), dtype=np.uint8)
    damage_mask[0:2, 0:5] = 1  # 10 px no-damage
    damage_mask[2, 0:5] = 2  # 5 px minor-damage
    damage_mask[3, 0:3] = 3  # 3 px major-damage
    damage_mask[3, 3:5] = 4  # 2 px destroyed

    regions = extract_change_regions(building_mask, damage_mask, min_area=1)

    assert len(regions) == 1
    r = regions[0]
    assert r["region_id"] == 1
    assert r["bbox"] == [0, 0, 5, 4]  # x, y, w, h
    assert r["area"] == 20
    assert r["class_pixel_counts"] == {
        "background": 0,
        "no-damage": 10,
        "minor-damage": 5,
        "major-damage": 3,
        "destroyed": 2,
    }
    assert r["dominant_class"] == "no-damage"
    assert r["status"] == "unchanged"
    assert r["affected_fraction"] == pytest.approx((5 + 3 + 2) / 20)
    # (10*0 + 5*25 + 3*65 + 2*100) / 20 = 520 / 20 = 26.0
    assert r["severity_score"] == pytest.approx(26.0)


def test_two_separate_regions_sorted_by_area_descending():
    building_mask = np.zeros((10, 10), dtype=np.uint8)
    building_mask[0:2, 0:2] = 1  # 4 px
    building_mask[5:9, 5:9] = 1  # 16 px

    damage_mask = np.ones((10, 10), dtype=np.uint8)

    regions = extract_change_regions(building_mask, damage_mask, min_area=1)

    assert len(regions) == 2
    assert regions[0]["area"] == 16
    assert regions[0]["region_id"] == 1
    assert regions[1]["area"] == 4
    assert regions[1]["region_id"] == 2


def test_small_component_filtered_by_min_area():
    building_mask = np.zeros((10, 10), dtype=np.uint8)
    building_mask[0, 0] = 1  # 1 px, below threshold
    building_mask[5:9, 5:9] = 1  # 16 px

    damage_mask = np.ones((10, 10), dtype=np.uint8)

    regions = extract_change_regions(building_mask, damage_mask, min_area=5)

    assert len(regions) == 1
    assert regions[0]["area"] == 16


def test_dominant_class_tie_breaks_toward_more_severe():
    building_mask = np.ones((1, 4), dtype=np.uint8)
    damage_mask = np.array([[2, 2, 4, 4]], dtype=np.uint8)  # 2 minor, 2 destroyed - tied

    regions = extract_change_regions(building_mask, damage_mask, min_area=1)

    assert len(regions) == 1
    assert regions[0]["dominant_class"] == "destroyed"
    assert regions[0]["status"] == "affected"


def test_unclassified_region_has_none_severity():
    building_mask = np.ones((3, 3), dtype=np.uint8)
    damage_mask = np.zeros((3, 3), dtype=np.uint8)  # Stage 2 says background everywhere

    regions = extract_change_regions(building_mask, damage_mask, min_area=1)

    assert len(regions) == 1
    assert regions[0]["dominant_class"] == "background"
    assert regions[0]["status"] == "unclassified"
    assert regions[0]["severity_score"] is None


def test_region_count_stable_under_translation():
    def make_masks(offset):
        oy, ox = offset
        building_mask = np.zeros((30, 30), dtype=np.uint8)
        damage_mask = np.zeros((30, 30), dtype=np.uint8)
        building_mask[3 + oy : 9 + oy, 3 + ox : 11 + ox] = 1
        damage_mask[3 + oy : 9 + oy, 3 + ox : 11 + ox] = 3
        building_mask[18 + oy : 24 + oy, 18 + ox : 26 + ox] = 1
        damage_mask[18 + oy : 24 + oy, 18 + ox : 26 + ox] = 1
        return building_mask, damage_mask

    b0, d0 = make_masks((0, 0))
    b1, d1 = make_masks((2, 3))  # trivial translation, well within bounds

    regions0 = extract_change_regions(b0, d0, min_area=1)
    regions1 = extract_change_regions(b1, d1, min_area=1)

    assert len(regions0) == len(regions1) == 2
    assert sorted(r["area"] for r in regions0) == sorted(r["area"] for r in regions1)


def test_shape_mismatch_raises_value_error():
    with pytest.raises(ValueError):
        extract_change_regions(np.zeros((4, 4), dtype=np.uint8), np.zeros((5, 5), dtype=np.uint8))
