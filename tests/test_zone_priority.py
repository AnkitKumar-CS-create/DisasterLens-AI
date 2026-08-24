"""Unit tests for inference/zone_priority.py - pure Python, no model/API
involved, run against synthetic building/zone dicts with known,
hand-computed expected values (same style as test_priority.py /
test_clustering.py)."""

import pytest

from inference.priority import priority_level
from inference.zone_priority import DENSITY_BONUS, DENSITY_BONUS_PERCENTILE, apply_zone_density_bonus


def _building(building_id, zone_id, priority_score, reasons=None):
    return {
        "building_id": building_id,
        "zone_id": zone_id,
        "priority_score": priority_score,
        "priority_level": priority_level(priority_score),
        "priority_reasons": list(reasons or ["no_damage_detected"]),
    }


def _zone(zone_id, bbox, affected_building_count, building_ids):
    return {
        "zone_id": zone_id,
        "bbox": bbox,
        "affected_building_count": affected_building_count,
        "building_ids": building_ids,
    }


def test_single_zone_gets_no_bonus_but_still_gets_density_fields():
    buildings = [_building(1, 1, 40.0)]
    zones = [_zone(1, [0, 0, 100, 100], affected_building_count=1, building_ids=[1])]

    apply_zone_density_bonus(buildings, zones)

    assert zones[0]["density"] == pytest.approx(1 / (100 * 100))
    assert zones[0]["dense_affected_zone"] is False
    assert buildings[0]["priority_score"] == pytest.approx(40.0)  # unchanged
    assert "dense_affected_zone" not in buildings[0]["priority_reasons"]


def test_identical_density_zones_get_no_bonus():
    # Same affected_building_count and same bbox area -> identical density,
    # no meaningful spread to compare - nothing is "unusually" dense.
    buildings = [_building(1, 1, 30.0), _building(2, 2, 30.0)]
    zones = [
        _zone(1, [0, 0, 100, 100], affected_building_count=2, building_ids=[1]),
        _zone(2, [0, 0, 100, 100], affected_building_count=2, building_ids=[2]),
    ]

    apply_zone_density_bonus(buildings, zones)

    assert zones[0]["dense_affected_zone"] is False
    assert zones[1]["dense_affected_zone"] is False
    assert buildings[0]["priority_score"] == pytest.approx(30.0)
    assert buildings[1]["priority_score"] == pytest.approx(30.0)


def test_denser_zone_gets_bonus_sparser_zone_does_not():
    # Zone 1: 10 affected buildings packed into a small 10x10 box -> dense.
    # Zone 2: 1 affected building in a huge 1000x1000 box -> sparse.
    buildings = [_building(1, 1, 50.0), _building(2, 2, 50.0)]
    zones = [
        _zone(1, [0, 0, 10, 10], affected_building_count=10, building_ids=[1]),
        _zone(2, [0, 0, 1000, 1000], affected_building_count=1, building_ids=[2]),
    ]

    apply_zone_density_bonus(buildings, zones)

    assert zones[0]["density"] > zones[1]["density"]
    assert zones[0]["dense_affected_zone"] is True
    assert zones[1]["dense_affected_zone"] is False

    assert buildings[0]["priority_score"] == pytest.approx(50.0 + DENSITY_BONUS)
    assert buildings[0]["priority_reasons"][-1] == "dense_affected_zone"
    assert buildings[1]["priority_score"] == pytest.approx(50.0)  # unchanged
    assert "dense_affected_zone" not in buildings[1]["priority_reasons"]


def test_bonus_is_clamped_at_100():
    buildings = [_building(1, 1, 98.0), _building(2, 2, 10.0)]
    zones = [
        _zone(1, [0, 0, 10, 10], affected_building_count=10, building_ids=[1]),
        _zone(2, [0, 0, 1000, 1000], affected_building_count=1, building_ids=[2]),
    ]

    apply_zone_density_bonus(buildings, zones)

    assert buildings[0]["priority_score"] == pytest.approx(100.0)  # 98 + 5 clamped, not 103
    assert buildings[0]["priority_level"] == "CRITICAL"


def test_zone_priority_score_recomputed_as_max_of_bonused_members():
    # Zone 1 (dense) has two members; its own priority_score must reflect
    # the MAX of their post-bonus scores, not the pre-bonus max.
    buildings = [_building(1, 1, 60.0), _building(2, 1, 70.0), _building(3, 2, 90.0)]
    zones = [
        _zone(1, [0, 0, 10, 10], affected_building_count=10, building_ids=[1, 2]),
        _zone(2, [0, 0, 1000, 1000], affected_building_count=1, building_ids=[3]),
    ]

    apply_zone_density_bonus(buildings, zones)

    assert zones[0]["priority_score"] == pytest.approx(70.0 + DENSITY_BONUS)
    assert zones[0]["priority_level"] == priority_level(70.0 + DENSITY_BONUS)
    assert zones[1]["priority_score"] == pytest.approx(90.0)  # sparse zone, untouched


def test_percentile_threshold_matches_numpy(monkeypatch):
    # Sanity-check the module actually uses DENSITY_BONUS_PERCENTILE (75)
    # rather than a hardcoded value, by lowering it and confirming a
    # previously-excluded zone becomes included.
    buildings = [_building(1, 1, 20.0), _building(2, 2, 20.0), _building(3, 3, 20.0)]
    zones = [
        _zone(1, [0, 0, 10, 10], affected_building_count=10, building_ids=[1]),  # densest
        _zone(2, [0, 0, 100, 100], affected_building_count=5, building_ids=[2]),  # middle
        _zone(3, [0, 0, 1000, 1000], affected_building_count=1, building_ids=[3]),  # sparsest
    ]

    apply_zone_density_bonus(buildings, zones)
    assert zones[1]["dense_affected_zone"] is False  # 75th percentile excludes the middle zone

    import inference.zone_priority as zp
    monkeypatch.setattr(zp, "DENSITY_BONUS_PERCENTILE", 0.0)
    buildings2 = [_building(1, 1, 20.0), _building(2, 2, 20.0), _building(3, 3, 20.0)]
    zones2 = [
        _zone(1, [0, 0, 10, 10], affected_building_count=10, building_ids=[1]),
        _zone(2, [0, 0, 100, 100], affected_building_count=5, building_ids=[2]),
        _zone(3, [0, 0, 1000, 1000], affected_building_count=1, building_ids=[3]),
    ]
    zp.apply_zone_density_bonus(buildings2, zones2)
    assert all(z["dense_affected_zone"] for z in zones2)  # 0th percentile includes everyone
