"""Unit tests for inference/clustering.py - pure numpy, no model/API
involved, run against synthetic building dicts with known geometry (same
style as test_priority.py / test_building_extraction.py)."""

import pytest

from inference.clustering import cluster_buildings_into_zones


def _make_building(building_id, bbox, status, damage_class="no-damage", severity_score=0.0,
                    confidence=0.9, review_required=False, priority_score=0.0):
    return {
        "building_id": building_id,
        "bbox": bbox,
        "status": status,
        "damage_class": damage_class,
        "severity_score": severity_score,
        "confidence": confidence,
        "review_required": review_required,
        "priority_score": priority_score,
    }


def test_zero_affected_buildings_returns_no_zones():
    buildings = [
        _make_building(1, [0, 0, 10, 10], "unchanged"),
        _make_building(2, [5, 5, 10, 10], "unchanged"),
    ]

    zones = cluster_buildings_into_zones(buildings, distance_threshold=100)

    assert zones == []
    assert all(b["zone_id"] is None for b in buildings)


def test_isolated_affected_building_becomes_its_own_zone():
    buildings = [
        _make_building(1, [0, 0, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
        _make_building(2, [900, 900, 10, 10], "affected", damage_class="minor-damage", severity_score=25, priority_score=25),
    ]

    zones = cluster_buildings_into_zones(buildings, distance_threshold=50)

    assert len(zones) == 2
    assert {z["building_count"] for z in zones} == {1, 1}
    assert buildings[0]["zone_id"] != buildings[1]["zone_id"]
    assert buildings[0]["zone_id"] is not None
    assert buildings[1]["zone_id"] is not None


def test_dense_group_merges_into_one_zone():
    # Three affected buildings, centroids ~14px apart - well within a
    # generous threshold, so all three should merge into one zone.
    buildings = [
        _make_building(1, [0, 0, 10, 10], "affected", damage_class="minor-damage", severity_score=25, priority_score=25),
        _make_building(2, [10, 0, 10, 10], "affected", damage_class="major-damage", severity_score=65, priority_score=65),
        _make_building(3, [0, 10, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
    ]

    zones = cluster_buildings_into_zones(buildings, distance_threshold=50)

    assert len(zones) == 1
    zone = zones[0]
    assert zone["building_count"] == 3
    assert zone["affected_building_count"] == 3
    assert zone["severe_building_count"] == 2  # major-damage + destroyed
    assert zone["priority_score"] == pytest.approx(100.0)  # max of members
    assert zone["priority_level"] == "CRITICAL"
    assert all(b["zone_id"] == zone["zone_id"] for b in buildings)


def test_distant_buildings_are_not_merged():
    buildings = [
        _make_building(1, [0, 0, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
        _make_building(2, [500, 500, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
    ]

    zones = cluster_buildings_into_zones(buildings, distance_threshold=50)

    assert len(zones) == 2
    assert buildings[0]["zone_id"] != buildings[1]["zone_id"]


def test_configurable_distance_threshold_changes_grouping():
    buildings = [
        _make_building(1, [0, 0, 10, 10], "affected", damage_class="minor-damage", severity_score=25, priority_score=25),
        _make_building(2, [80, 0, 10, 10], "affected", damage_class="minor-damage", severity_score=25, priority_score=25),
    ]

    tight = cluster_buildings_into_zones(buildings, distance_threshold=10)
    assert len(tight) == 2

    for b in buildings:
        b["zone_id"] = None  # reset between runs, same as a fresh response would have

    loose = cluster_buildings_into_zones(buildings, distance_threshold=200)
    assert len(loose) == 1
    assert loose[0]["building_count"] == 2


def test_unchanged_building_included_for_context_but_not_counted_as_affected():
    buildings = [
        _make_building(1, [0, 0, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
        _make_building(2, [10, 0, 10, 10], "unchanged", damage_class="no-damage", severity_score=0.0, priority_score=0.0),
    ]

    zones = cluster_buildings_into_zones(buildings, distance_threshold=50)

    assert len(zones) == 1
    zone = zones[0]
    assert zone["building_count"] == 2
    assert zone["affected_building_count"] == 1
    assert buildings[1]["zone_id"] == zone["zone_id"]  # unchanged building still traceable to the zone


def test_pure_unchanged_cluster_is_discarded():
    buildings = [
        _make_building(1, [0, 0, 10, 10], "unchanged", damage_class="no-damage"),
        _make_building(2, [10, 0, 10, 10], "unchanged", damage_class="no-damage"),
    ]

    zones = cluster_buildings_into_zones(buildings, distance_threshold=50)

    assert zones == []
    assert all(b["zone_id"] is None for b in buildings)


def test_unclassified_building_excluded_from_clustering_even_when_close():
    buildings = [
        _make_building(1, [0, 0, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
        _make_building(2, [10, 0, 10, 10], "unclassified", damage_class="background", severity_score=None, priority_score=10),
    ]

    zones = cluster_buildings_into_zones(buildings, distance_threshold=50)

    assert len(zones) == 1
    assert zones[0]["building_count"] == 1  # unclassified building not included
    assert buildings[1]["zone_id"] is None  # never assigned to any zone


def test_zone_ids_ordered_by_affected_building_count_descending():
    buildings = [
        # Small zone: 1 affected building, isolated.
        _make_building(1, [0, 0, 10, 10], "affected", damage_class="minor-damage", severity_score=25, priority_score=25),
        # Large zone: 2 affected buildings, close together, far from building 1.
        _make_building(2, [500, 500, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
        _make_building(3, [510, 500, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
    ]

    zones = cluster_buildings_into_zones(buildings, distance_threshold=50)

    assert len(zones) == 2
    assert zones[0]["zone_id"] == 1
    assert zones[0]["affected_building_count"] == 2
    assert zones[1]["zone_id"] == 2
    assert zones[1]["affected_building_count"] == 1


def test_zone_aggregate_fields_are_hand_computed_correctly():
    buildings = [
        _make_building(1, [0, 0, 10, 10], "affected", damage_class="minor-damage",
                        severity_score=25.0, confidence=0.6, priority_score=25.0),
        _make_building(2, [10, 0, 10, 10], "affected", damage_class="destroyed",
                        severity_score=100.0, confidence=0.9, review_required=True, priority_score=100.0),
    ]

    zones = cluster_buildings_into_zones(buildings, distance_threshold=50)

    assert len(zones) == 1
    z = zones[0]
    assert z["average_severity"] == pytest.approx((25.0 + 100.0) / 2)
    assert z["average_confidence"] == pytest.approx((0.6 + 0.9) / 2)
    assert z["review_required_count"] == 1
    assert z["dominant_damage_class"] in {"minor-damage", "destroyed"}  # tie, either is valid
    assert z["bbox"] == [0, 0, 20, 10]  # union bbox of both buildings
    assert z["building_ids"] == sorted(z["building_ids"])  # building order preserved from input


def test_min_samples_default_is_backward_compatible_single_linkage():
    # A "chain" of buildings each ~40px from the next, spanning much
    # farther than distance_threshold end-to-end - the exact chaining
    # scenario the module's docstring warns about. At the default
    # min_samples=1 every point is core, so this must still merge into
    # one zone (unchanged Sprint 4 behavior), even though Sprint 14 adds
    # real DBSCAN underneath.
    buildings = [
        _make_building(1, [0, 0, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
        _make_building(2, [40, 0, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
        _make_building(3, [80, 0, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
        _make_building(4, [120, 0, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
    ]

    zones = cluster_buildings_into_zones(buildings, distance_threshold=50)

    assert len(zones) == 1
    assert zones[0]["building_count"] == 4
    assert all(b["zone_id"] is not None for b in buildings)


def test_min_samples_above_one_flags_isolated_building_as_noise():
    # Building 1 has no neighbor within range -> never core, never
    # bordering a core point -> real DBSCAN noise, excluded from every
    # zone (zone_id stays None) - this is the new behavior min_samples>1
    # opts into; buildings 2/3 are close enough to co-occur as each
    # other's neighbor, so together they satisfy min_samples=2 and form
    # a real (2-member) core cluster.
    buildings = [
        _make_building(1, [0, 0, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
        _make_building(2, [500, 500, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
        _make_building(3, [510, 500, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
    ]

    zones = cluster_buildings_into_zones(buildings, distance_threshold=50, min_samples=2)

    assert len(zones) == 1
    assert zones[0]["building_ids"] == [2, 3]
    assert buildings[0]["zone_id"] is None  # noise
    assert buildings[1]["zone_id"] is not None
    assert buildings[2]["zone_id"] is not None


def test_min_samples_above_one_keeps_dense_area_as_zone():
    # A tight triangle of 3 mutually-close buildings: with min_samples=2
    # each has >=2 neighbors (including itself), so all three are core
    # and merge into one zone exactly as with min_samples=1.
    buildings = [
        _make_building(1, [0, 0, 10, 10], "affected", damage_class="minor-damage", severity_score=25, priority_score=25),
        _make_building(2, [10, 0, 10, 10], "affected", damage_class="major-damage", severity_score=65, priority_score=65),
        _make_building(3, [0, 10, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
    ]

    zones = cluster_buildings_into_zones(buildings, distance_threshold=50, min_samples=2)

    assert len(zones) == 1
    assert zones[0]["building_count"] == 3
    assert all(b["zone_id"] is not None for b in buildings)


def test_border_point_does_not_bridge_two_core_clusters():
    # Two dense 2x2-grid clusters (A: building_ids 1-4, B: 5-8), each
    # internally within ~14px (well under distance_threshold) so every
    # member is core at min_samples=4. A single bridge building (id 9)
    # sits exactly far enough that it is within distance_threshold of
    # ONE member of A and ONE member of B (so it's a genuine border
    # candidate for both) but no others - giving it only 3 total
    # neighbors (itself + 1 from each side), below min_samples=4, so the
    # bridge itself is non-core. Real DBSCAN says a non-core point joins
    # whichever core cluster it borders (here: A, found first by index
    # order) without merging the two core clusters together.
    buildings = [
        _make_building(1, [0, 0, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
        _make_building(2, [10, 0, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
        _make_building(3, [0, 10, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
        _make_building(4, [10, 10, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
        _make_building(5, [110, 0, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
        _make_building(6, [120, 0, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
        _make_building(7, [110, 10, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
        _make_building(8, [120, 10, 10, 10], "affected", damage_class="destroyed", severity_score=100, priority_score=100),
        _make_building(9, [60, 0, 10, 10], "affected", damage_class="minor-damage", severity_score=25, priority_score=25),
    ]

    zones = cluster_buildings_into_zones(buildings, distance_threshold=50.5, min_samples=4)

    assert len(zones) == 2
    assert {zone["building_count"] for zone in zones} == {5, 4}  # A+bridge, B alone
    bridge_zone_id = buildings[8]["zone_id"]  # building_id 9
    assert bridge_zone_id is not None  # attached as a border member, not noise
    a_zone_ids = {buildings[i]["zone_id"] for i in range(4)}  # building_ids 1-4
    b_zone_ids = {buildings[i]["zone_id"] for i in range(4, 8)}  # building_ids 5-8
    assert a_zone_ids == {bridge_zone_id}  # bridge joined A's zone specifically
    assert b_zone_ids != a_zone_ids  # B stayed a separate zone, not merged via the bridge


def test_deterministic_results_across_repeated_runs():
    def fresh_buildings():
        return [
            _make_building(1, [0, 0, 10, 10], "affected", damage_class="minor-damage", severity_score=25, priority_score=25),
            _make_building(2, [15, 0, 10, 10], "affected", damage_class="major-damage", severity_score=65, priority_score=65),
            _make_building(3, [400, 400, 10, 10], "unchanged", damage_class="no-damage"),
        ]

    zones_a = cluster_buildings_into_zones(fresh_buildings(), distance_threshold=50)
    zones_b = cluster_buildings_into_zones(fresh_buildings(), distance_threshold=50)

    assert zones_a == zones_b
