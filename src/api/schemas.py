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


class HealthResponse(BaseModel):
    status: str
    device: str | None = None
    stage1_epoch: int | None = None
    stage2_epoch: int | None = None
