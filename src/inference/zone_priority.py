"""Sprint 13: zone-density priority bonus - the one item from priority.py's
own "Deliberately NOT included" list (spatial/zone context) that this
project ultimately does implement, as a narrow, explicit, OPT-IN second
pass rather than a reversal of that reasoning.

WHY THIS ISN'T THE CIRCULAR DEPENDENCY priority.py WARNED ABOUT: that
warning was about zone membership feeding back into clustering itself
(buildings -> priority -> clustering -> ...), which would be genuinely
circular. This module never touches clustering - inference/clustering.py
is completely unmodified, and cluster_buildings_into_zones() still never
reads priority_score. Instead this is a strictly one-directional SECOND
PASS, applied after zones already exist:

    buildings -> severity/base priority (priority.py, unchanged)
              -> clustering (clustering.py, unchanged, geometry only)
              -> zone stats incl. zone.priority_score = max(members)
              -> [THIS MODULE] zone density -> bonus applied to member
                 buildings' priority_score
              -> zone.priority_score RECOMPUTED so it isn't stale
                 relative to the buildings it aggregates

Acyclic, not circular: density is read from already-final zone geometry,
never fed back into who's in which zone.

WHAT "DENSITY" MEANS HERE: affected_building_count divided by the zone's
own pixel bbox area (width x height, in raw pixels of the response's
image resolution) - buildings per pixel^2, WITHIN THIS ONE ANALYSIS ONLY.
No physical/real-world area unit is implied (this pipeline has no
geographic resolution for uploaded images - the same standing limitation
as clustering.py/change_analysis.py), and no cross-image "typical
density" baseline is used (this project has not measured one, and
inventing one would be a fabricated claim) - only a RELATIVE comparison
among the zones present in this one response.

WHICH ZONES GET THE BONUS: zones at or above the 75th percentile of
density among this analysis's own zones - reusing the same quartile
vocabulary (25/50/75) already established for severity/priority levels,
rather than inventing a new absolute threshold this project has no data
to calibrate against. Requires at least 2 zones with a genuine spread in
density (not all identical) - with fewer than that, "denser than the
rest" is not a meaningful comparison, so nothing is bonused.

BONUS SIZE: +5, half of priority.py's REVIEW_REQUIRED_BONUS (10) - a
smaller, secondary signal by design, so zone density can nudge a
building's priority without ever letting it outweigh the building's own
actual severity or review-required standing.
"""

import numpy as np

from inference.priority import priority_level

DENSITY_BONUS = 5.0
DENSITY_BONUS_PERCENTILE = 75.0


def _zone_density(zone: dict) -> float:
    _, _, w, h = zone["bbox"]
    area = w * h
    return (zone["affected_building_count"] / area) if area > 0 else 0.0


def apply_zone_density_bonus(buildings: list[dict], zones: list[dict]) -> None:
    """Mutates both `buildings` and `zones` in place. `zones` must be the
    real output of inference.clustering.cluster_buildings_into_zones(buildings,
    ...) - i.e. already reflects `buildings`' current zone_id assignments -
    called with the buildings list AFTER inference.priority.
    attach_priority_to_buildings() has already run.

    Every zone gets `density` and `dense_affected_zone` fields regardless
    of whether any bonus ends up applying. Buildings in a zone at or above
    the density percentile threshold get DENSITY_BONUS added to
    priority_score (clamped to 100, matching priority.py's own clamping),
    priority_level recomputed from the new score, and "dense_affected_zone"
    appended to priority_reasons. Every zone's priority_score/priority_level
    is then recomputed as the max of its (possibly now-bonused) members,
    so it's never stale relative to the buildings it aggregates - the
    exact same aggregation rule clustering.py's _build_zone used originally.
    """
    for z in zones:
        z["density"] = _zone_density(z)
        z["dense_affected_zone"] = False

    if len(zones) >= 2:
        densities = [z["density"] for z in zones]
        if max(densities) > min(densities):
            threshold = float(np.percentile(densities, DENSITY_BONUS_PERCENTILE))
            dense_zone_ids = {z["zone_id"] for z in zones if z["density"] >= threshold}

            for z in zones:
                if z["zone_id"] in dense_zone_ids:
                    z["dense_affected_zone"] = True

            for b in buildings:
                if b["zone_id"] in dense_zone_ids:
                    b["priority_score"] = round(min(100.0, b["priority_score"] + DENSITY_BONUS), 1)
                    b["priority_level"] = priority_level(b["priority_score"])
                    b["priority_reasons"].append("dense_affected_zone")

    building_by_id = {b["building_id"]: b for b in buildings}
    for z in zones:
        members = [building_by_id[bid] for bid in z["building_ids"]]
        z["priority_score"] = max(m["priority_score"] for m in members)
        z["priority_level"] = priority_level(z["priority_score"])
