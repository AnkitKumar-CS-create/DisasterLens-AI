"""Building-level priority scoring (Sprint 4), built entirely on Sprint
1-3 outputs already attached to each building dict - no new model
inference, no new inputs beyond what BuildingInstance already carries.

WHAT "PRIORITY" MEANS HERE: an explainable ranking of "which buildings
should a responder look at first", not a formal triage protocol and not
an official damage/safety rating (same disclaimer posture as
severity.py's SEVERITY_WEIGHTS and uncertainty.py's confidence system).

METHODOLOGY - deliberately a simple two-term SUM, not a multi-factor
weighted blend, so it stays in one sentence: priority_score is this
building's own severity_score (0-100, already the project's one
established damage-magnitude number - see severity.py), plus a fixed
+10-point REVIEW_REQUIRED_BONUS if the building is flagged
review_required (Sprint 3) - because a building the system itself is
uncertain about carries real urgency (it needs a human look) regardless
of whether its severity estimate can be trusted, and should not silently
rank below an equally-scored but fully-confident building. The result is
clamped to [0, 100], the same scale severity_score already uses.

    priority_score = min(100, (severity_score or 0) + (10 if review_required else 0))

Deliberately NOT included as separate weighted terms:
  - affected_fraction: already reflected in severity_score itself (a
    building's severity_score is computed FROM its classified pixels,
    which affected_fraction is also derived from at this granularity -
    see BuildingInstance docs) - including it again would double-count
    the same underlying signal, not add new information.
  - confidence: already reflected indirectly via review_required (low
    confidence is one of review_required's own trigger rules - see
    uncertainty.py) - folding it in a second time as a separate weighted
    term would not add information and would make the formula harder to
    state in one sentence.
  - building area (pixels): explicitly excluded. Without geographic
    resolution (no GSD - see README's standing limitation on physical
    units), a larger pixel footprint does not reliably mean a larger
    real-world building within one image, let alone across different
    uploads - using it as a scoring input would imply a physical-size
    claim this project cannot support. It remains available as context
    (BuildingInstance.area) but is not scored.
  - spatial context (zone membership) is NOT a term in THIS function's
    formula - a building's score here still depends only on its own
    fields, independently explainable without knowing about any other
    building or zone. Sprint 13 (see inference/zone_priority.py) does
    apply a narrow, explicit, OPT-IN zone-density bonus, but as a
    separate SECOND PASS run after this function and after clustering.py
    - never inside attach_priority_to_buildings() itself, and
    clustering.py still never reads priority_score, so the graph stays
    acyclic (buildings -> priority -> clustering -> zone density -> bonus
    applied back to buildings' priority_score), not circular. See
    zone_priority.py's module docstring for the full reasoning.

PRIORITY LEVELS: LOW / MEDIUM / HIGH / CRITICAL at the same 25/50/75
quartile cut points as severity.py's SEVERITY_LEVEL_THRESHOLDS - reused
deliberately, not reinvented, since priority_score's dominant term IS
severity_score on that same 0-100 scale.

PRIORITY REASONS: a short list of human-readable strings explaining the
score - one entry describing the building's own damage-class standing
(severe_damage / moderate_damage / unclassified_disagreement /
no_damage_detected), plus every one of the building's own
review_reasons verbatim when review_required is True (Sprint 3's rules
are reused directly, not re-derived under new names). Sprint 13's
zone_priority.py appends one further reason, 'dense_affected_zone', to
this same list - after this function returns, not as part of it.
"""

from inference.uncertainty import SEVERE_DAMAGE_CLASSES

REVIEW_REQUIRED_BONUS = 10.0

# Reuses severity.py's SEVERITY_LEVEL_THRESHOLDS values exactly (25/50/75)
# rather than importing the dict directly, to avoid a hard coupling where
# a future change to severity labeling silently changes priority labeling
# too - the shared value is a deliberate, documented choice above, not an
# accidental dependency.
PRIORITY_LEVEL_THRESHOLDS = {"LOW": 25, "MEDIUM": 50, "HIGH": 75}  # CRITICAL is >= HIGH


def priority_level(score: float) -> str:
    if score < PRIORITY_LEVEL_THRESHOLDS["LOW"]:
        return "LOW"
    if score < PRIORITY_LEVEL_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    if score < PRIORITY_LEVEL_THRESHOLDS["HIGH"]:
        return "HIGH"
    return "CRITICAL"


def _priority_reasons(building: dict) -> list[str]:
    reasons = []
    if building["damage_class"] in SEVERE_DAMAGE_CLASSES:
        reasons.append("severe_damage")
    elif building["damage_class"] == "minor-damage":
        reasons.append("moderate_damage")
    elif building["status"] == "unclassified":
        reasons.append("unclassified_disagreement")
    else:
        reasons.append("no_damage_detected")

    if building["review_required"]:
        reasons.extend(building["review_reasons"])

    return reasons


def attach_priority_to_buildings(buildings: list[dict]) -> list[dict]:
    """Mutates and returns `buildings` (as produced by
    inference.building_extraction.extract_buildings and then
    inference.uncertainty.attach_confidence_to_buildings, in that order -
    this function requires severity_score, review_required, and
    review_reasons to already be present on each dict), adding
    priority_score / priority_level / priority_reasons to each.
    """
    for b in buildings:
        severity_component = b["severity_score"] if b["severity_score"] is not None else 0.0
        bonus = REVIEW_REQUIRED_BONUS if b["review_required"] else 0.0
        score = round(min(100.0, severity_component + bonus), 1)

        b["priority_score"] = score
        b["priority_level"] = priority_level(score)
        b["priority_reasons"] = _priority_reasons(b)

    return buildings
