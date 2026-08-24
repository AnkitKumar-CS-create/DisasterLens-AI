"""Spatial clustering of buildings into affected zones (Sprint 4), built
entirely on Sprint 1-3 building records (bbox geometry + priority fields
already attached by inference.priority.attach_priority_to_buildings) - no
new model inference, no new inputs.

WHAT A "ZONE" IS: a spatially-connected group of buildings - by pixel-
space bounding-box centroid distance only (this pipeline has no
geographic resolution for uploaded images, exactly the same standing
limitation documented for change_analysis.py's pixel-area figures) - that
contains at least one building with status=="affected" (real detected
damage). Zones are a MODEL-DERIVED spatial grouping for triage, NOT an
official administrative boundary, evacuation zone, or any kind of
verified geographic designation. Distances are in raw pixels of the
response's image resolution; the same "no physical units" caveat applies
here as everywhere else in this pipeline.

WHY status=="unclassified" BUILDINGS ARE EXCLUDED FROM CLUSTERING: on
real xBD tiles, Stage 1/Stage 2 disagreement pixels ("unclassified"
status - see building_extraction.py) are frequently numerous, small
fragments scattered throughout a scene (observed during Sprint 3
verification: 183 of 251 buildings on one real tile). Including them in
the clustering pool risks exactly the failure mode "do not cluster
unrelated distant buildings together" warns against: a chain of small
disagreement fragments could bridge two genuinely separate affected areas
into one artificially large zone. Only CONFIRMED classifications
(status in {"affected", "unchanged"} - cases where Stage 1 and Stage 2
agree a building is present) participate in zone formation.
`unclassified` buildings still exist in the response with `zone_id: null`.

METHODOLOGY: real DBSCAN - two buildings are "neighbors" iff their
bbox-centroid pixel distance is <= `distance_threshold` (default
DEFAULT_CLUSTER_DISTANCE_PX, configurable per-request via the API's
`cluster_distance_px` parameter). A building is a CORE point if it has
>= `min_samples` neighbors, counting itself (the standard scikit-learn
convention). Core points that are each other's neighbors join the same
cluster (union-find over core-core edges only - no new dependency, the
same fundamental "group by connectivity" operation change_regions.py
already performs via cv2.connectedComponents, just on sparse point
coordinates). Non-core (BORDER) points join whichever core point's
cluster they neighbor (first one found, deterministic for fixed input
order) but do not merge two core clusters together the way a naive
single-linkage union of every edge would - this is what keeps two dense
areas connected only by a sparse bridge of border points from becoming
one artificially large zone. Points that are neither core nor a neighbor
of any core point are NOISE - excluded from every zone, `zone_id` stays
null.

**`min_samples=1` (the default) is intentionally the exact backward-
compatible case**: every point trivially has >= 1 neighbor (itself), so
every point is core, there is no noise, and core-core unioning reduces
to plain single-linkage connected-components - the algorithm this module
used before Sprint 14, byte-for-byte the same result. Real DBSCAN
noise/outlier filtering only activates when a caller opts in with
`min_samples > 1` (Sprint 14, `min_samples` form field on
`/api/v1/predict`).

A candidate zone (of core+border members) is kept only if it contains at
least one `affected`-status building; otherwise it is discarded (it
represents undamaged buildings that happen to be geographically close,
not an "affected zone").

KNOWN LIMITATION - CHAINING: at the default `min_samples=1`, this is
still plain single-linkage, which can merge a long line of buildings
into one zone even though the two ends are farther apart than
`distance_threshold`, if each consecutive pair is within threshold of
each other. Raising `min_samples` mitigates this (a "chain" of isolated
buildings each only 1-2 neighbors deep stops being core, so it can no
longer bridge two denser areas), but does not eliminate it - a chain
thick enough to keep every link a core point can still merge. This is a
well-understood, documented property of the algorithm, not a bug - see
README's "Known limitations".
"""

from collections import Counter

import numpy as np

from inference.priority import priority_level

DEFAULT_CLUSTER_DISTANCE_PX = 100.0
DEFAULT_MIN_SAMPLES = 1
ZONE_MEMBER_STATUSES = frozenset({"affected", "unchanged"})


def _centroid(bbox: list[int]) -> tuple[float, float]:
    x, y, w, h = bbox
    return (x + w / 2.0, y + h / 2.0)


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[ri] = rj


def _build_zone(members: list[dict]) -> dict:
    affected_members = [m for m in members if m["status"] == "affected"]
    severe_members = [m for m in members if m["damage_class"] in {"major-damage", "destroyed"}]
    review_members = [m for m in members if m["review_required"]]

    xs = [m["bbox"][0] for m in members]
    ys = [m["bbox"][1] for m in members]
    x2s = [m["bbox"][0] + m["bbox"][2] for m in members]
    y2s = [m["bbox"][1] + m["bbox"][3] for m in members]
    min_x, min_y, max_x, max_y = min(xs), min(ys), max(x2s), max(y2s)

    centroids = [_centroid(m["bbox"]) for m in members]
    centroid_x = sum(c[0] for c in centroids) / len(centroids)
    centroid_y = sum(c[1] for c in centroids) / len(centroids)

    severity_values = [m["severity_score"] for m in members if m["severity_score"] is not None]
    average_severity = round(sum(severity_values) / len(severity_values), 1) if severity_values else None
    average_confidence = round(sum(m["confidence"] for m in members) / len(members), 3)

    # Zone priority = the MAX of its members' priority_score, not the mean
    # - a responder needs to know a zone contains its worst building, not
    # a diluted average that could hide one critical case among calmer
    # neighbors.
    zone_priority_score = max(m["priority_score"] for m in members)
    zone_level = priority_level(zone_priority_score)

    # Dominant damage class among AFFECTED members only, so undamaged
    # buildings caught in the same spatial cluster don't dilute "what
    # kind of damage actually defines this zone".
    class_source = affected_members or members
    dominant_damage_class = Counter(m["damage_class"] for m in class_source).most_common(1)[0][0]

    return {
        "building_count": len(members),
        "affected_building_count": len(affected_members),
        "severe_building_count": len(severe_members),
        "review_required_count": len(review_members),
        "average_severity": average_severity,
        "average_confidence": average_confidence,
        "priority_score": zone_priority_score,
        "priority_level": zone_level,
        "dominant_damage_class": dominant_damage_class,
        "bbox": [min_x, min_y, max_x - min_x, max_y - min_y],
        "centroid": [round(centroid_x, 1), round(centroid_y, 1)],
        "building_ids": [m["building_id"] for m in members],
    }


def cluster_buildings_into_zones(
    buildings: list[dict],
    distance_threshold: float = DEFAULT_CLUSTER_DISTANCE_PX,
    min_samples: int = DEFAULT_MIN_SAMPLES,
) -> list[dict]:
    """buildings: list of BuildingInstance-shaped dicts, already carrying
    priority_score/priority_level (from inference.priority) - mutated in
    place to add a `zone_id` (int, or None if excluded from clustering,
    a DBSCAN noise point when min_samples > 1, or left in a zone that had
    no affected members and was discarded).

    Returns the list of zone dicts, sorted by affected_building_count
    descending, each with a 1-based zone_id assigned after sorting - the
    same "stable, human-friendly id order" convention already used for
    ChangeRegion.region_id and BuildingInstance.building_id.
    """
    for b in buildings:
        b["zone_id"] = None

    candidates = [b for b in buildings if b["status"] in ZONE_MEMBER_STATUSES]
    if not candidates:
        return []

    centroids = np.array([_centroid(b["bbox"]) for b in candidates])
    n = len(candidates)

    # Full pairwise distance matrix - candidate counts stay in the low
    # hundreds per image in practice, so O(n^2) here is trivial (the same
    # tradeoff the previous single-linkage loop already made, just
    # triangularly). Diagonal is 0, so a point always counts as its own
    # neighbor, matching scikit-learn's min_samples convention below.
    diffs = centroids[:, None, :] - centroids[None, :, :]
    dist_matrix = np.linalg.norm(diffs, axis=2)
    neighbor_counts = (dist_matrix <= distance_threshold).sum(axis=1)
    is_core = neighbor_counts >= min_samples

    uf = _UnionFind(n)
    # Only CORE-to-core edges merge clusters - two dense areas bridged
    # only by a shared non-core (border) point must NOT become one zone,
    # or this degrades back into the plain single-linkage chaining this
    # module's docstring warns about.
    for i in range(n):
        if not is_core[i]:
            continue
        for j in np.nonzero(dist_matrix[i] <= distance_threshold)[0]:
            if is_core[j]:
                uf.union(i, int(j))

    # Border points attach to whichever core neighbor is found first
    # (deterministic given fixed input order); points with no core
    # neighbor at all are noise and stay unassigned to any zone.
    assigned_root: list[int | None] = [None] * n
    for i in range(n):
        if is_core[i]:
            assigned_root[i] = uf.find(i)
            continue
        for j in np.nonzero(dist_matrix[i] <= distance_threshold)[0]:
            if is_core[j]:
                assigned_root[i] = uf.find(int(j))
                break

    groups: dict[int, list[dict]] = {}
    for i in range(n):
        if assigned_root[i] is None:
            continue  # DBSCAN noise - not dense enough to belong to any zone
        groups.setdefault(assigned_root[i], []).append(candidates[i])

    zones = []
    for members in groups.values():
        if not any(m["status"] == "affected" for m in members):
            continue  # undamaged buildings that happen to be nearby - not an affected zone
        zones.append(_build_zone(members))

    zones.sort(key=lambda z: z["affected_building_count"], reverse=True)
    building_by_id = {b["building_id"]: b for b in buildings}
    for i, zone in enumerate(zones, start=1):
        zone["zone_id"] = i
        for building_id in zone["building_ids"]:
            building_by_id[building_id]["zone_id"] = i

    return zones
