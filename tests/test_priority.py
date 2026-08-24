"""Unit tests for inference/priority.py - pure Python, no model/API
involved, run against synthetic building dicts with known, hand-computed
expected values (same style as test_uncertainty.py)."""

import pytest

from inference.priority import (
    PRIORITY_LEVEL_THRESHOLDS,
    REVIEW_REQUIRED_BONUS,
    attach_priority_to_buildings,
    priority_level,
)


def _make_building(severity_score, damage_class, status, review_required, review_reasons=None):
    return {
        "severity_score": severity_score,
        "damage_class": damage_class,
        "status": status,
        "review_required": review_required,
        "review_reasons": review_reasons or [],
    }


def test_severe_damage_without_review():
    [b] = attach_priority_to_buildings(
        [_make_building(65.0, "major-damage", "affected", review_required=False)]
    )

    assert b["priority_score"] == pytest.approx(65.0)
    assert b["priority_level"] == "HIGH"
    assert b["priority_reasons"] == ["severe_damage"]


def test_severe_damage_with_review_bonus_pushes_to_critical():
    [b] = attach_priority_to_buildings(
        [_make_building(65.0, "major-damage", "affected", review_required=True, review_reasons=["ambiguous_margin"])]
    )

    assert b["priority_score"] == pytest.approx(65.0 + REVIEW_REQUIRED_BONUS)
    assert b["priority_level"] == "CRITICAL"
    assert b["priority_reasons"] == ["severe_damage", "ambiguous_margin"]


def test_destroyed_with_review_clamps_at_100():
    [b] = attach_priority_to_buildings(
        [_make_building(100.0, "destroyed", "affected", review_required=True, review_reasons=["low_confidence"])]
    )

    assert b["priority_score"] == pytest.approx(100.0)  # clamped, not 110
    assert b["priority_level"] == "CRITICAL"


def test_no_severity_score_still_gets_review_bonus():
    [b] = attach_priority_to_buildings(
        [_make_building(None, "background", "unclassified", review_required=True, review_reasons=["stage_disagreement"])]
    )

    assert b["priority_score"] == pytest.approx(REVIEW_REQUIRED_BONUS)
    assert b["priority_level"] == "LOW"
    assert b["priority_reasons"] == ["unclassified_disagreement", "stage_disagreement"]


def test_no_damage_no_review_is_lowest_priority():
    [b] = attach_priority_to_buildings(
        [_make_building(0.0, "no-damage", "unchanged", review_required=False)]
    )

    assert b["priority_score"] == pytest.approx(0.0)
    assert b["priority_level"] == "LOW"
    assert b["priority_reasons"] == ["no_damage_detected"]


def test_minor_damage_reason():
    [b] = attach_priority_to_buildings(
        [_make_building(25.0, "minor-damage", "affected", review_required=False)]
    )

    assert b["priority_reasons"] == ["moderate_damage"]
    assert b["priority_level"] == "MEDIUM"  # exactly at the LOW/MEDIUM boundary


@pytest.mark.parametrize(
    "score,expected",
    [
        (0.0, "LOW"),
        (24.9, "LOW"),
        (25.0, "MEDIUM"),
        (49.9, "MEDIUM"),
        (50.0, "HIGH"),
        (74.9, "HIGH"),
        (75.0, "CRITICAL"),
        (100.0, "CRITICAL"),
    ],
)
def test_priority_level_boundaries(score, expected):
    assert priority_level(score) == expected
    assert PRIORITY_LEVEL_THRESHOLDS == {"LOW": 25, "MEDIUM": 50, "HIGH": 75}


def test_attach_priority_preserves_list_order_and_mutates_in_place():
    buildings = [
        _make_building(10.0, "no-damage", "unchanged", review_required=False),
        _make_building(90.0, "destroyed", "affected", review_required=False),
    ]
    result = attach_priority_to_buildings(buildings)

    assert result is buildings  # mutated in place, same list object
    assert [b["priority_score"] for b in result] == [10.0, 90.0]
