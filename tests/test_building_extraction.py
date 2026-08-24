"""Unit tests for inference/building_extraction.py - pure numpy/OpenCV, no
model/API involved, run against synthetic masks with known, hand-computed
expected values (same style as test_change_regions.py)."""

import numpy as np
import pytest

from inference.building_extraction import extract_buildings
from inference.change_regions import extract_change_regions


def test_no_buildings_returns_empty_list():
    building_mask = np.zeros((10, 10), dtype=np.uint8)
    damage_mask = np.zeros((10, 10), dtype=np.uint8)

    assert extract_buildings(building_mask, damage_mask, min_area=1) == []


def test_unclassified_building_has_none_severity():
    building_mask = np.ones((3, 3), dtype=np.uint8)
    damage_mask = np.zeros((3, 3), dtype=np.uint8)  # Stage 2 says background everywhere

    buildings = extract_buildings(building_mask, damage_mask, min_area=1)

    assert len(buildings) == 1
    b = buildings[0]
    assert b["status"] == "unclassified"
    assert b["damage_class"] == "background"
    assert b["severity_score"] is None
    assert b["change_level"] == "LOW"
    assert b["region_id"] == 1
    assert b["building_id"] == 1


def test_centroid_is_bbox_midpoint():
    # Sprint 5: building_extraction.py computes centroid alongside bbox,
    # rather than requiring every consumer (e.g. the frontend map) to
    # recompute it - this is IMAGE-SPACE pixel geometry, not geographic
    # coordinates (see README "Operational Map").
    building_mask = np.zeros((10, 10), dtype=np.uint8)
    damage_mask = np.zeros((10, 10), dtype=np.uint8)
    building_mask[2:6, 3:9] = 1  # bbox [x=3, y=2, w=6, h=4]
    damage_mask[2:6, 3:9] = 1

    [b] = extract_buildings(building_mask, damage_mask, min_area=1)

    assert b["bbox"] == [3, 2, 6, 4]
    assert b["centroid"] == pytest.approx([3 + 6 / 2, 2 + 4 / 2])


def test_unaffected_building_is_reported_unchanged():
    building_mask = np.ones((4, 4), dtype=np.uint8)
    damage_mask = np.ones((4, 4), dtype=np.uint8)  # all no-damage

    buildings = extract_buildings(building_mask, damage_mask, min_area=1)

    assert len(buildings) == 1
    b = buildings[0]
    assert b["status"] == "unchanged"
    assert b["damage_class"] == "no-damage"
    assert b["affected_fraction"] == 0.0
    assert b["change_level"] == "LOW"
    assert b["severity_score"] == pytest.approx(0.0)


def test_region_splits_into_two_buildings_by_status():
    # One connected 2x10 block (a single change region) with an unchanged
    # half and an affected half - Sprint 1's region-level view blends these
    # into one majority-vote entry; Sprint 2 should report two buildings.
    building_mask = np.ones((2, 10), dtype=np.uint8)
    damage_mask = np.zeros((2, 10), dtype=np.uint8)
    damage_mask[:, 0:5] = 1  # no-damage
    damage_mask[:, 5:10] = 2  # minor-damage

    regions = extract_change_regions(building_mask, damage_mask, min_area=1)
    assert len(regions) == 1  # one connected blob at the region level

    buildings = extract_buildings(building_mask, damage_mask, min_area=1)
    assert len(buildings) == 2
    by_status = {b["status"]: b for b in buildings}
    assert set(by_status) == {"unchanged", "affected"}

    unchanged = by_status["unchanged"]
    assert unchanged["area"] == 10
    assert unchanged["region_id"] == regions[0]["region_id"] == 1
    assert unchanged["damage_class"] == "no-damage"
    assert unchanged["affected_fraction"] == 0.0
    assert unchanged["change_level"] == "LOW"
    assert unchanged["severity_score"] == pytest.approx(0.0)

    affected = by_status["affected"]
    assert affected["area"] == 10
    assert affected["region_id"] == 1
    assert affected["damage_class"] == "minor-damage"
    assert affected["affected_fraction"] == pytest.approx(1.0)
    assert affected["change_level"] == "HIGH"
    assert affected["severity_score"] == pytest.approx(25.0)


def test_region_id_matches_change_regions_numbering():
    building_mask = np.zeros((20, 20), dtype=np.uint8)
    damage_mask = np.zeros((20, 20), dtype=np.uint8)
    building_mask[0:4, 0:4] = 1  # 16px, no-damage - larger, region/building 1
    damage_mask[0:4, 0:4] = 1
    building_mask[15:17, 15:17] = 1  # 4px, destroyed - smaller, region/building 2
    damage_mask[15:17, 15:17] = 4

    regions = extract_change_regions(building_mask, damage_mask, min_area=1)
    assert len(regions) == 2
    assert regions[0]["area"] == 16
    assert regions[1]["area"] == 4

    buildings = extract_buildings(building_mask, damage_mask, min_area=1)
    assert len(buildings) == 2
    big = next(b for b in buildings if b["area"] == 16)
    small = next(b for b in buildings if b["area"] == 4)

    assert big["region_id"] == regions[0]["region_id"] == 1
    assert big["building_id"] == 1  # sorted by area descending, same as regions
    assert small["region_id"] == regions[1]["region_id"] == 2
    assert small["building_id"] == 2


def test_building_bbox_is_contained_within_its_region_bbox():
    # One building intersecting (contained within) exactly one region -
    # the documented invariant: a building's pixels are always a subset of
    # its region's pixels, so it can never span more than one region.
    building_mask = np.zeros((10, 10), dtype=np.uint8)
    damage_mask = np.zeros((10, 10), dtype=np.uint8)
    building_mask[2:8, 2:8] = 1  # one 6x6 region
    damage_mask[2:5, 2:8] = 1  # top half no-damage
    damage_mask[5:8, 2:8] = 3  # bottom half major-damage

    regions = extract_change_regions(building_mask, damage_mask, min_area=1)
    buildings = extract_buildings(building_mask, damage_mask, min_area=1)

    assert len(regions) == 1
    rx, ry, rw, rh = regions[0]["bbox"]

    assert len(buildings) == 2  # unchanged sub-cluster + affected sub-cluster
    for b in buildings:
        bx, by, bw, bh = b["bbox"]
        assert bx >= rx and by >= ry
        assert bx + bw <= rx + rw
        assert by + bh <= ry + rh
        assert b["region_id"] == regions[0]["region_id"]


def test_touching_same_status_components_still_merge():
    # Two "physically separate" 2x2 blocks, touching diagonally
    # (8-connected), both no-damage - documents the known connected-
    # component limitation: this module cannot split two adjacent
    # same-status buildings from each other.
    building_mask = np.zeros((6, 6), dtype=np.uint8)
    damage_mask = np.zeros((6, 6), dtype=np.uint8)
    building_mask[0:2, 0:2] = 1
    building_mask[2:4, 2:4] = 1  # diagonally touches the first block at (1,1)-(2,2)
    damage_mask[building_mask == 1] = 1

    buildings = extract_buildings(building_mask, damage_mask, min_area=1)

    assert len(buildings) == 1
    assert buildings[0]["area"] == 8


def test_min_area_filters_small_status_subcluster_within_a_larger_region():
    # One region above the area threshold containing a tiny sub-cluster of
    # a different damage status - the sub-cluster (not the whole region)
    # is below min_area and should be dropped on its own.
    building_mask = np.zeros((10, 10), dtype=np.uint8)
    damage_mask = np.zeros((10, 10), dtype=np.uint8)
    building_mask[0:4, 0:6] = 1  # 4x6 = 24px block
    damage_mask[0:4, 0:6] = 1  # all no-damage by default
    damage_mask[0, 5] = 4  # 1 destroyed pixel within it - below min_area

    buildings = extract_buildings(building_mask, damage_mask, min_area=5)

    assert len(buildings) == 1
    assert buildings[0]["status"] == "unchanged"
    assert buildings[0]["area"] == 23  # 24 - 1 dropped destroyed pixel


def test_shape_mismatch_raises_value_error():
    with pytest.raises(ValueError):
        extract_buildings(np.zeros((4, 4), dtype=np.uint8), np.zeros((5, 5), dtype=np.uint8))
