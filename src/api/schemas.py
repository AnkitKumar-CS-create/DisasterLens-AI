"""Pydantic request/response models for the inference API."""

from pydantic import BaseModel, Field


class BuildingResult(BaseModel):
    pixel_fraction: float = Field(..., description="Fraction of pixels classified as building")
    mean_probability: float = Field(..., description="Mean Stage 1 sigmoid probability across the image")
    threshold: float = Field(..., description="Probability threshold used to binarize the building mask")


class DamageClassResult(BaseModel):
    class_name: str
    class_index: int
    pixel_count: int
    pixel_fraction: float


class DamageResult(BaseModel):
    classes_present: list[str] = Field(..., description="Non-background damage classes found in the prediction")
    per_class: list[DamageClassResult]


class ImageInfo(BaseModel):
    width: int
    height: int


class ModelInfo(BaseModel):
    stage1_checkpoint: str
    stage1_epoch: int
    stage2_checkpoint: str
    stage2_epoch: int
    device: str
    stage1_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    stage2_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class Visualizations(BaseModel):
    original_pre: str = Field(..., description="Base64-encoded PNG of the pre-disaster input image")
    original_post: str = Field(..., description="Base64-encoded PNG of the post-disaster input image")
    building_overlay: str = Field(..., description="Base64-encoded PNG: pre-disaster image with building mask overlay")
    damage_overlay: str = Field(..., description="Base64-encoded PNG: post-disaster image with damage mask overlay")
    combined_overlay: str = Field(..., description="Base64-encoded PNG: building + damage overlays combined")
    change_map: str | None = Field(
        None,
        description="Base64-encoded PNG: post-disaster image with building area tinted by "
        "unchanged/damage-severity, dimmed elsewhere. Null if it could not be generated.",
    )
    change_regions_overlay: str | None = Field(
        None,
        description="Base64-encoded PNG: the change_map above with each change_analysis.regions "
        "entry drawn as a labeled, colored bounding box. Null if it could not be generated, or if "
        "there were no regions to draw.",
    )


class ChangeRegion(BaseModel):
    """One discrete connected-component region of detected building area,
    derived from the same building_mask/damage_mask as the rest of
    ChangeAnalysis - see src/inference/change_regions.py. Sprint 1 scope:
    identifies WHERE change happened and its per-class breakdown. Building-
    level identity is a separate, finer-grained approximation - see
    BuildingInstance/BuildingAssessment below (Sprint 2) - and confidence /
    priority scoring are still separate, later sprints.
    """

    region_id: int = Field(..., description="1-based id, stable within one response, ordered by area descending")
    bbox: list[int] = Field(..., description="[x, y, width, height] in pixels, at the response's image resolution")
    area: int = Field(..., description="Region area in pixels")
    class_pixel_counts: dict[str, int] = Field(..., description="Per damage-class pixel count within this region")
    dominant_class: str = Field(
        ..., description="Damage class name with the most pixels in this region (ties favor the more severe class)"
    )
    status: str = Field(..., description="unchanged / affected / unclassified, derived from dominant_class")
    affected_fraction: float = Field(..., description="Fraction of this region's pixels classified minor/major/destroyed")
    change_level: str = Field(
        ..., description="LOW/MODERATE/HIGH heuristic bucket of this region's affected_fraction, "
        "same thresholds as the whole-image overall_change_level"
    )
    severity_score: float | None = Field(
        None, description="0-100 weighted severity score for this region only (see inference/severity.py "
        "SEVERITY_WEIGHTS), null if the region has no classified pixels"
    )


class ChangeAnalysis(BaseModel):
    """Before/after change statistics derived from the existing Stage 1
    building_mask and Stage 2 damage_mask - all pixel-area based (this
    pipeline has no geographic resolution for uploaded images, so no
    physical units are reported). See src/inference/change_analysis.py.
    """

    available: bool = Field(..., description="False if change statistics could not be computed for this pair")
    message: str | None = Field(None, description="Explanation when available=False")
    detected_building_pixels: int
    total_pixels: int
    detected_building_area_fraction: float = Field(..., description="Detected building pixels / total image pixels")
    unchanged_building_pixels: int
    affected_building_pixels: int
    unclassified_building_pixels: int = Field(
        ..., description="Building pixels where Stage 1 and Stage 2 disagree (Stage 2 predicted background)"
    )
    unchanged_building_fraction: float = Field(..., description="Of detected building area")
    affected_building_fraction: float = Field(..., description="Of detected building area")
    major_destroyed_pixels: int
    major_destroyed_fraction: float = Field(..., description="Of detected building area")
    total_damage_pixels: int = Field(..., description="minor+major+destroyed pixels, whole image")
    total_damage_area_fraction: float = Field(..., description="Of total image pixels")
    overall_change_level: str = Field(
        ..., description="MODEL-DERIVED heuristic bucket of affected_building_fraction: NONE/LOW/MODERATE/HIGH"
    )
    regions: list[ChangeRegion] = Field(
        default_factory=list,
        description="Discrete connected-component change regions within the detected building area "
        "(Sprint 1). Empty when available=False.",
    )


class BuildingInstance(BaseModel):
    """One building-level damage-assessment record (Sprint 2), derived from
    the same building_mask/damage_mask as ChangeAnalysis above - see
    src/inference/building_extraction.py for exactly how buildings are
    identified and associated with change regions.

    NOT true building-instance segmentation: this is a connected-component
    approximation, sub-divided by damage status within each change region
    - the same fundamental limitation as ChangeRegion and
    SeverityAssessment.buildings_detected (touching buildings that share
    the same damage status still merge into one record). Building
    footprints come from Stage 1 (pre-disaster image only); damage
    classification comes from Stage 2 (pre+post pair) - see "The two-stage
    ML system" in README.md.
    """

    building_id: int = Field(..., description="1-based id, stable within one response, ordered by area descending")
    region_id: int = Field(
        ...,
        description="The change_analysis.regions entry this building's pixels were derived from - see "
        "'Building-to-region association' in README.md for the exact rule. A building's pixels are always "
        "a subset of exactly one region's pixels, so this is never ambiguous.",
    )
    bbox: list[int] = Field(..., description="[x, y, width, height] in pixels, at the response's image resolution")
    centroid: list[float] = Field(
        ..., description="[x, y] bbox midpoint in pixels - IMAGE-SPACE coordinates, not real-world geographic "
        "latitude/longitude (this pipeline has no geographic resolution for uploaded images - see "
        "'Operational Map' in README.md). Provided so map-style clients don't need to recompute it from bbox."
    )
    area: int = Field(..., description="Building area in pixels")
    class_pixel_counts: dict[str, int] = Field(..., description="Per damage-class pixel count within this building")
    damage_class: str = Field(
        ..., description="Damage class name with the most pixels in this building (ties favor the more severe class)"
    )
    status: str = Field(
        ..., description="unchanged / affected / unclassified - by construction, every pixel in one building "
        "shares this status (see building_extraction.py)"
    )
    affected_fraction: float = Field(
        ..., description="Fraction of this building's pixels classified minor/major/destroyed - typically 0.0 or "
        "1.0, since status-partitioning already made the building homogeneous"
    )
    change_level: str = Field(
        ..., description="LOW/MODERATE/HIGH bucket of affected_fraction, same thresholds as ChangeRegion - "
        "closely correlated with `status` at this granularity, not an independent signal"
    )
    severity_score: float | None = Field(
        None, description="0-100 weighted severity score for this building only (see inference/severity.py "
        "SEVERITY_WEIGHTS), null if the building has no classified pixels"
    )
    confidence: float = Field(
        ..., description="Sprint 3: mean Stage 2 softmax max-class-probability over this building's pixels, "
        "0-1. A RELATIVE ranking signal only, NOT a calibrated probability of correctness - see "
        "'Confidence & Uncertainty' in README.md for the measured (uncalibrated) relationship to accuracy."
    )
    calibrated_confidence: float = Field(
        ..., description="Sprint 7: temperature-scaled version of `confidence` (divides Stage 2 logits by "
        "BuildingAssessment.calibration_temperature before softmax, fit post-hoc against the real validation "
        "split - see 'Model Calibration' in README.md and GET /api/v1/calibration). A closer approximation to "
        "true probability-of-correctness than raw `confidence`, but NOT used for confidence_level, "
        "review_required, or priority_score, which all remain on raw `confidence` for stability. Equals "
        "`confidence` exactly when calibration_available is False (temperature=1.0, no calibration effect)."
    )
    confidence_level: str = Field(
        ..., description="HIGH / MEDIUM / LOW bucket of `confidence`, thresholds empirically grounded on the "
        "real validation split (see inference/uncertainty.py) - echoed in BuildingAssessment.confidence_thresholds"
    )
    mean_margin: float = Field(
        ..., description="Mean gap between the top-1 and top-2 class softmax probabilities over this building's "
        "pixels, 0-1. Small values mean the model was genuinely torn between two classes."
    )
    mean_entropy: float = Field(
        ..., description="Mean normalized Shannon entropy (0-1) of the full 5-class softmax distribution over "
        "this building's pixels - captures spread across ALL classes, not just the top two (see mean_margin)."
    )
    alternative_class: str = Field(
        ..., description="The most common per-pixel runner-up damage class within this building - i.e. what "
        "the model's second choice usually was where it wasn't voting for `damage_class`."
    )
    review_required: bool = Field(
        ..., description="True if any review_reasons apply - see BuildingAssessment for the exact rule "
        "definitions and thresholds."
    )
    review_reasons: list[str] = Field(
        default_factory=list,
        description="Which review rule(s) triggered: low_confidence / ambiguous_margin / "
        "severe_damage_uncertain / stage_disagreement. Empty when review_required is False.",
    )
    priority_score: float = Field(
        ..., description="Sprint 4: this building's own severity_score (0 if null) plus a +10 bonus if "
        "review_required, PLUS (Sprint 13) a further +5 if this building's zone is dense_affected_zone "
        "(see ZoneAssessment.density_bonus) - clamped to 0-100 after every bonus. See 'Priority Scoring' "
        "in README.md for the exact formula and why each term was or wasn't included."
    )
    priority_level: str = Field(
        ..., description="LOW / MEDIUM / HIGH / CRITICAL bucket of priority_score, at the same 25/50/75 "
        "cut points as severity.py's SEVERITY_LEVEL_THRESHOLDS - echoed in ZoneAssessment.priority_thresholds"
    )
    priority_reasons: list[str] = Field(
        default_factory=list,
        description="Human-readable basis for the score: one damage-class reason (severe_damage / "
        "moderate_damage / unclassified_disagreement / no_damage_detected) plus this building's own "
        "review_reasons verbatim when review_required is True, plus (Sprint 13) 'dense_affected_zone' "
        "when this building's zone triggered ZoneAssessment.density_bonus.",
    )
    zone_id: int | None = Field(
        None, description="The ZoneAssessment.zones entry this building belongs to, if any. Null if this "
        "building's status is 'unclassified' (excluded from clustering - see 'Spatial Clustering' in "
        "README.md), if it was part of a cluster with no affected buildings (discarded, not a meaningful "
        "'affected zone'), or (Sprint 14) if ZoneAssessment.min_samples > 1 and this building is a real "
        "DBSCAN noise point - not dense enough to be a core point or border any core point's zone."
    )


class BuildingAssessment(BaseModel):
    """Sprint 2: per-building damage assessment, derived from the same
    building_mask/damage_mask as change_analysis and severity above - no
    new model inference. See src/inference/building_extraction.py.
    Sprint 3 adds confidence/uncertainty/review fields to each building -
    see src/inference/uncertainty.py and "Confidence & Uncertainty" in
    README.md for the full methodology. Sprint 4 adds priority/zone
    fields - see src/inference/priority.py and clustering.py.
    """

    available: bool = Field(
        ..., description="False only if building extraction raised an unexpected error for this pair - "
        "unlike ChangeAnalysis, a legitimate zero-building result is still available=True with an empty list"
    )
    message: str | None = Field(None, description="Explanation when available=False")
    buildings: list[BuildingInstance] = Field(default_factory=list)
    building_count: int = Field(..., description="len(buildings), provided as a convenience count")
    review_required_count: int = Field(
        ..., description="Convenience count of buildings with review_required=True"
    )
    confidence_thresholds: dict[str, float] = Field(
        ..., description="The exact LOW/MEDIUM cutoffs used for confidence_level (confidence >= MEDIUM's "
        "value is HIGH) - see inference/uncertainty.py for how these were empirically chosen"
    )
    ambiguous_margin_threshold: float = Field(
        ..., description="mean_margin below this value contributes the 'ambiguous_margin' review reason"
    )
    severe_damage_classes: list[str] = Field(
        ..., description="damage_class values that contribute the 'severe_damage_uncertain' review reason "
        "when confidence_level is not HIGH"
    )
    calibration_available: bool = Field(
        ..., description="Sprint 7: whether a fitted temperature-scaling calibration report was found at "
        "startup. False means every building's calibrated_confidence equals its raw confidence "
        "(temperature=1.0) - see GET /api/v1/calibration for the full report."
    )
    calibration_temperature: float = Field(
        ..., description="Sprint 7: the fitted temperature scalar applied to produce calibrated_confidence. "
        "1.0 when calibration_available is False. See 'Model Calibration' in README.md."
    )


class AffectedZone(BaseModel):
    """One spatially-connected group of buildings containing at least one
    affected building (Sprint 4) - see src/inference/clustering.py for the
    exact clustering rule.

    NOT an official administrative boundary, evacuation zone, or verified
    geographic designation - a model-derived spatial grouping for triage
    only, in raw pixel coordinates (this pipeline has no geographic
    resolution for uploaded images - the same standing limitation as
    change_analysis.py's pixel-area figures).
    """

    zone_id: int = Field(..., description="1-based id, stable within one response, ordered by affected_building_count descending")
    building_count: int = Field(..., description="Total buildings in this zone, including unchanged ones caught nearby for context")
    affected_building_count: int = Field(..., description="Of building_count, how many have status=='affected'")
    severe_building_count: int = Field(..., description="Of building_count, how many have damage_class in major-damage/destroyed")
    review_required_count: int = Field(..., description="Of building_count, how many have review_required=True")
    average_severity: float | None = Field(
        None, description="Mean severity_score across this zone's buildings that have one; null if none do"
    )
    average_confidence: float = Field(..., description="Mean confidence across this zone's buildings")
    priority_score: float = Field(
        ..., description="The MAXIMUM priority_score among this zone's buildings, not an average - a zone's "
        "urgency is set by its worst building, not diluted by calmer neighbors"
    )
    priority_level: str = Field(..., description="LOW / MEDIUM / HIGH / CRITICAL bucket of priority_score, same thresholds as BuildingInstance")
    density: float = Field(
        ..., description="Sprint 13: affected_building_count / (bbox width * height), buildings per square pixel "
        "- IMAGE-SPACE only, not a real-world density (no geographic resolution for uploaded images), and only "
        "meaningful as a RELATIVE comparison to other zones in this same response, never across responses."
    )
    dense_affected_zone: bool = Field(
        ..., description="Sprint 13: true if this zone's density is at or above the "
        "ZoneAssessment.density_bonus_percentile among this response's own zones - its member buildings' "
        "priority_score already includes ZoneAssessment.density_bonus (see 'dense_affected_zone' in "
        "BuildingInstance.priority_reasons for which ones)."
    )
    dominant_damage_class: str = Field(..., description="Most common damage_class among this zone's affected buildings")
    bbox: list[float] = Field(..., description="[x, y, width, height] pixel bounding box enclosing every building in this zone")
    centroid: list[float] = Field(
        ..., description="[x, y] pixel centroid, the mean of this zone's building centroids - IMAGE-SPACE "
        "coordinates, not real-world geographic latitude/longitude (see 'Operational Map' in README.md)"
    )
    building_ids: list[int] = Field(..., description="BuildingInstance.building_id values belonging to this zone - use to drill down zone -> buildings")


class ZoneAssessment(BaseModel):
    """Sprint 4: affected zones formed by clustering building_assessment's
    buildings by spatial proximity - no new model inference. See
    src/inference/clustering.py for the exact methodology.
    """

    available: bool = Field(
        ..., description="False only if clustering raised an unexpected error - a legitimate zero-zone "
        "result (e.g. no affected buildings) is still available=True with an empty list"
    )
    message: str | None = Field(None, description="Explanation when available=False")
    zones: list[AffectedZone] = Field(default_factory=list)
    zone_count: int = Field(..., description="len(zones), provided as a convenience count")
    cluster_distance_px: float = Field(
        ..., description="The pixel distance threshold actually used for this response - configurable per "
        "request via /api/v1/predict's cluster_distance_px form field"
    )
    min_samples: int = Field(
        ..., description="Sprint 14: the DBSCAN minPts value actually used for this response - configurable "
        "per request via /api/v1/predict's min_samples form field. 1 (the default) means every zone member "
        "is automatically a core point (Sprint 4's original single-linkage behavior, no noise filtering); "
        "values above 1 mean some candidate buildings may have been excluded as noise (see "
        "BuildingInstance.zone_id) - see 'Spatial Clustering' in README.md for the full methodology."
    )
    density_bonus: float = Field(
        ..., description="Sprint 13: priority_score points added to buildings in a zone with "
        "dense_affected_zone=true (see inference/zone_priority.py)"
    )
    density_bonus_percentile: float = Field(
        ..., description="Sprint 13: the density percentile (among this response's own zones) at or above which "
        "a zone is flagged dense_affected_zone - e.g. 75 means the top quartile by density in this response"
    )


class SeverityAssessment(BaseModel):
    """Model-derived severity score - NOT an official disaster-risk or
    structural-safety rating. See src/inference/severity.py for the exact
    deterministic weighting formula and label thresholds, both echoed
    below for transparency.
    """

    available: bool = Field(..., description="False if a severity score could not be computed")
    message: str | None = Field(None, description="Explanation when available=False")
    severity_score: float | None = Field(None, description="0-100, weighted average over classified building pixels")
    severity_label: str = Field(..., description="LOW / MODERATE / HIGH / CRITICAL / N/A")
    buildings_detected: int = Field(
        ..., description="Naive connected-components count on the building mask - not true instance segmentation"
    )
    classified_building_pixels: int = Field(..., description="Denominator used for severity_score")
    weights: dict[str, float] = Field(..., description="Per-class weight used in the score (0-100 scale)")
    level_thresholds: dict[str, float] = Field(..., description="Score cutoffs for LOW/MODERATE/HIGH (CRITICAL is >= HIGH)")


class PredictResponse(BaseModel):
    building: BuildingResult
    damage: DamageResult
    image: ImageInfo
    inference_time_sec: float
    model_info: ModelInfo
    visualizations: Visualizations
    change_analysis: ChangeAnalysis
    severity: SeverityAssessment
    building_assessment: BuildingAssessment
    zone_assessment: ZoneAssessment


class HealthResponse(BaseModel):
    status: str
    reason: str | None = None
    device: str | None = None
    stage1_epoch: int | None = None
    stage2_epoch: int | None = None


class CalibrationBucket(BaseModel):
    accuracy: float | None = Field(None, description="Measured pixel accuracy in this confidence bucket, null if no validation pixels fell in it")
    pixel_count: int = Field(..., description="Number of real validation-split true-building pixels in this bucket")


class CalibrationReport(BaseModel):
    """Sprint 7: GET /api/v1/calibration - the fitted temperature-scaling
    report, measured once against the real validation split (see
    inference/calibrate_confidence.py), served read-only. Not tied to any
    one /api/v1/predict request - it describes the loaded Stage 2
    checkpoint itself. available=False (not a 404) if no calibration
    report was found at startup, matching the degrade-gracefully pattern
    used by ChangeAnalysis/SeverityAssessment/etc.
    """

    available: bool = Field(..., description="False if no calibration report was found at startup")
    message: str | None = Field(None, description="Explanation when available=False")
    method: str | None = None
    fitted_at: str | None = Field(None, description="ISO 8601 UTC timestamp calibrate_confidence.py was run")
    stage2_checkpoint: str | None = None
    stage2_epoch: int | None = None
    stage2_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    val_split_tiles: int | None = None
    val_true_building_pixels: int | None = None
    temperature: float = Field(1.0, description="Fitted temperature scalar; 1.0 (no effect) when unavailable")
    ece_raw: float | None = Field(None, description="Expected Calibration Error of raw (uncalibrated) confidence, lower is better")
    ece_calibrated: float | None = Field(None, description="Expected Calibration Error after temperature scaling, lower is better")
    ece_num_bins: int | None = None
    bucket_accuracy_raw: dict[str, CalibrationBucket] | None = None
    bucket_accuracy_calibrated: dict[str, CalibrationBucket] | None = None
    notes: str | None = None
