"""Glue between the ML pipeline (src/inference/pipeline.py) and the API's
response schema: decodes uploaded image bytes, runs the existing tested
pipeline, computes summary statistics, renders visualizations, and encodes
everything into a PredictResponse. No model/training code lives here.
"""

import base64
import io
import logging
import time

import numpy as np
from PIL import Image, UnidentifiedImageError

from api.config import settings
from api.schemas import (
    BuildingAssessment,
    BuildingResult,
    ChangeAnalysis,
    DamageClassResult,
    DamageResult,
    ImageInfo,
    ModelInfo,
    PredictResponse,
    SeverityAssessment,
    Visualizations,
    ZoneAssessment,
)
from inference.building_extraction import extract_buildings
from inference.change_analysis import compute_change_analysis
from inference.clustering import DEFAULT_CLUSTER_DISTANCE_PX, DEFAULT_MIN_SAMPLES, cluster_buildings_into_zones
from inference.pipeline import DAMAGE_CLASS_NAMES, TwoStageInferencePipeline
from inference.priority import attach_priority_to_buildings
from inference.severity import SEVERITY_LEVEL_THRESHOLDS, compute_severity
from inference.uncertainty import (
    AMBIGUOUS_MARGIN_THRESHOLD,
    CONFIDENCE_LEVEL_THRESHOLDS,
    SEVERE_DAMAGE_CLASSES,
    attach_confidence_to_buildings,
    compute_calibrated_max_prob,
    compute_pixel_uncertainty,
    resize_pixel_uncertainty,
)
from inference.visualize import (
    draw_region_outlines,
    make_building_overlay,
    make_change_map,
    make_damage_overlay,
)
from inference.zone_priority import DENSITY_BONUS, DENSITY_BONUS_PERCENTILE, apply_zone_density_bonus

logger = logging.getLogger("terrashield.api")


class InvalidImageError(ValueError):
    """Raised for any client-caused input problem (bad file, shape mismatch)."""


def _decode_image(raw: bytes, field_name: str) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in {"PNG", "JPEG", "TIFF", "WEBP"}:
                raise InvalidImageError(f"'{field_name}' has an unsupported image format")
            if image.width * image.height > settings.max_image_pixels:
                raise InvalidImageError(f"'{field_name}' exceeds the decoded image pixel limit")
            return np.array(image.convert("RGB"))
    except InvalidImageError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise InvalidImageError(f"'{field_name}' exceeds the decoded image pixel limit") from exc
    except UnidentifiedImageError as exc:
        raise InvalidImageError(f"'{field_name}' is not a valid image file") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise InvalidImageError(f"Could not decode '{field_name}'") from exc


def _encode_png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_inference(
    pipeline: TwoStageInferencePipeline,
    pre_bytes: bytes,
    post_bytes: bytes,
    building_threshold: float,
    cluster_distance_px: float = DEFAULT_CLUSTER_DISTANCE_PX,
    min_samples: int = DEFAULT_MIN_SAMPLES,
) -> PredictResponse:
    pre_arr = _decode_image(pre_bytes, "pre_image")
    post_arr = _decode_image(post_bytes, "post_image")

    if pre_arr.shape != post_arr.shape:
        raise InvalidImageError(
            f"pre_image shape {pre_arr.shape} does not match post_image shape {post_arr.shape}"
        )

    t0 = time.time()
    result = pipeline.predict(pre_arr, post_arr, building_threshold=building_threshold)
    elapsed = time.time() - t0

    building_mask = result["building_mask"]
    damage_mask = result["damage_mask"]
    prob = result["building_prob_256"]
    logits = result["damage_logits_256"]

    if (
        np.isnan(prob).any()
        or np.isinf(prob).any()
        or np.isnan(logits).any()
        or np.isinf(logits).any()
    ):
        raise RuntimeError("Model produced NaN/Inf values during inference")

    h, w = result["orig_size"]
    total_px = h * w
    building_frac = float((building_mask == 1).mean())
    mean_prob = float(prob.mean())

    per_class = []
    classes_present = []
    for idx, name in enumerate(DAMAGE_CLASS_NAMES):
        count = int((damage_mask == idx).sum())
        per_class.append(
            DamageClassResult(
                class_name=name,
                class_index=idx,
                pixel_count=count,
                pixel_fraction=count / total_px,
            )
        )
        if idx != 0 and count > 0:
            classes_present.append(name)

    building_ov = make_building_overlay(pre_arr, building_mask)
    damage_ov = make_damage_overlay(post_arr, damage_mask)
    combined_ov = make_damage_overlay(building_ov, damage_mask)

    # Change analysis is derived entirely from building_mask + damage_mask,
    # already computed above for the existing stats/overlays.
    # Failures here must never break the rest of the response - the four
    # existing visualizations and all other stats are independent of this.
    try:
        change_stats = compute_change_analysis(building_mask, damage_mask)
    except Exception:
        logger.exception("Change analysis computation failed")
        change_stats = {
            "available": False,
            "message": "Change analysis could not be computed for this pair.",
            "detected_building_pixels": 0,
            "total_pixels": total_px,
            "detected_building_area_fraction": 0.0,
            "unchanged_building_pixels": 0,
            "affected_building_pixels": 0,
            "unclassified_building_pixels": 0,
            "unchanged_building_fraction": 0.0,
            "affected_building_fraction": 0.0,
            "major_destroyed_pixels": 0,
            "major_destroyed_fraction": 0.0,
            "total_damage_pixels": 0,
            "total_damage_area_fraction": 0.0,
            "overall_change_level": "NONE",
            "regions": [],
        }

    change_map_arr = None
    change_map_b64 = None
    if change_stats["available"]:
        try:
            change_map_arr = make_change_map(post_arr, building_mask, damage_mask)
            change_map_b64 = _encode_png_b64(change_map_arr)
        except Exception:
            logger.exception("Change map rendering failed")
            change_map_arr = None
            change_map_b64 = None

    # Change region overlay (Sprint 1) - drawn on top of the same change_map
    # array (not re-rendered from scratch), so it degrades independently:
    # a failure here loses only this one visualization, never change_map
    # or the underlying region statistics already in change_stats.
    change_regions_overlay_b64 = None
    if change_map_arr is not None and change_stats.get("regions"):
        try:
            change_regions_overlay_b64 = _encode_png_b64(
                draw_region_outlines(change_map_arr, change_stats["regions"])
            )
        except Exception:
            logger.exception("Change region overlay rendering failed")
            change_regions_overlay_b64 = None

    # Severity assessment - same resilience contract as change analysis
    # above: a failure here degrades only this one field, never the rest
    # of the response.
    try:
        severity_stats = compute_severity(building_mask, damage_mask)
    except Exception:
        logger.exception("Severity computation failed")
        severity_stats = {
            "available": False,
            "message": "Severity score could not be computed for this pair.",
            "severity_score": None,
            "severity_label": "N/A",
            "buildings_detected": 0,
            "classified_building_pixels": 0,
            "weights": {"no-damage": 0, "minor-damage": 25, "major-damage": 65, "destroyed": 100},
            "level_thresholds": dict(SEVERITY_LEVEL_THRESHOLDS),
        }

    # Building-level assessment (Sprint 2) + confidence/review (Sprint 3) -
    # derived from the same building_mask/damage_mask/damage_logits_256 as
    # everything above, no new model inference (damage_logits_256 was
    # already computed for the argmax that produced damage_mask - see
    # inference/pipeline.py). Unlike change_stats/severity_stats,
    # available=False here means the computation itself raised - a
    # legitimate zero-building result is still available=True with an
    # empty list (see api/schemas.BuildingAssessment).
    # Sprint 7: temperature-scaled confidence, from the calibration report
    # TwoStageInferencePipeline loaded once at startup (see pipeline.py /
    # calibrate_confidence.py) - degrades to None (attach_confidence_to_
    # buildings then sets calibrated_confidence == raw confidence) if no
    # report was found, never raises.
    calibration = pipeline.stage2_calibration
    calibrated_max_prob = None
    if calibration["available"]:
        calibrated_max_prob = resize_pixel_uncertainty(
            {"m": compute_calibrated_max_prob(logits, calibration["temperature"])}, h, w
        )["m"]

    try:
        buildings = extract_buildings(building_mask, damage_mask)
        pixel_uncertainty = resize_pixel_uncertainty(compute_pixel_uncertainty(logits), h, w)
        buildings = attach_confidence_to_buildings(buildings, pixel_uncertainty, calibrated_max_prob)
        buildings = attach_priority_to_buildings(buildings)
        building_stats = {
            "available": True,
            "message": None,
            "buildings": buildings,
            "building_count": len(buildings),
            "review_required_count": sum(1 for b in buildings if b["review_required"]),
            "confidence_thresholds": dict(CONFIDENCE_LEVEL_THRESHOLDS),
            "ambiguous_margin_threshold": AMBIGUOUS_MARGIN_THRESHOLD,
            "severe_damage_classes": sorted(SEVERE_DAMAGE_CLASSES),
            "calibration_available": calibration["available"],
            "calibration_temperature": calibration["temperature"],
        }
    except Exception:
        logger.exception("Building extraction / confidence / priority assessment failed")
        buildings = []
        building_stats = {
            "available": False,
            "message": "Building-level assessment could not be computed for this pair.",
            "buildings": [],
            "building_count": 0,
            "review_required_count": 0,
            "confidence_thresholds": dict(CONFIDENCE_LEVEL_THRESHOLDS),
            "ambiguous_margin_threshold": AMBIGUOUS_MARGIN_THRESHOLD,
            "severe_damage_classes": sorted(SEVERE_DAMAGE_CLASSES),
            "calibration_available": calibration["available"],
            "calibration_temperature": calibration["temperature"],
        }

    # Spatial clustering into affected zones (Sprint 4) - derived entirely
    # from the `buildings` list above (bbox geometry + priority fields
    # already attached), no new model inference. Independent try/except
    # from building_stats above so a clustering failure never loses the
    # (already successful) building list - and clustering an empty list
    # is itself well-defined (returns no zones), not an error.
    try:
        zones = cluster_buildings_into_zones(
            buildings, distance_threshold=cluster_distance_px, min_samples=min_samples
        )
        # Sprint 13: opt-in second pass, strictly after zone geometry is
        # final - see inference/zone_priority.py for why this isn't the
        # circular buildings<->zones dependency priority.py's own
        # docstring originally warned against. Mutates `buildings`
        # (already referenced by building_stats above) and `zones` in
        # place; same try/except boundary as clustering itself, since a
        # failure here means zone-derived priority data for this response
        # would be an inconsistent mix of bonused/un-bonused buildings.
        apply_zone_density_bonus(buildings, zones)
        zone_stats = {
            "available": True,
            "message": None,
            "zones": zones,
            "zone_count": len(zones),
            "cluster_distance_px": cluster_distance_px,
            "min_samples": min_samples,
            "density_bonus": DENSITY_BONUS,
            "density_bonus_percentile": DENSITY_BONUS_PERCENTILE,
        }
    except Exception:
        logger.exception("Spatial clustering failed")
        zone_stats = {
            "available": False,
            "message": "Affected-zone clustering could not be computed for this pair.",
            "zones": [],
            "zone_count": 0,
            "cluster_distance_px": cluster_distance_px,
            "min_samples": min_samples,
            "density_bonus": DENSITY_BONUS,
            "density_bonus_percentile": DENSITY_BONUS_PERCENTILE,
        }

    return PredictResponse(
        building=BuildingResult(
            pixel_fraction=building_frac,
            mean_probability=mean_prob,
            threshold=building_threshold,
        ),
        damage=DamageResult(classes_present=classes_present, per_class=per_class),
        image=ImageInfo(width=w, height=h),
        inference_time_sec=elapsed,
        model_info=ModelInfo(
            stage1_checkpoint=pipeline.stage1_ckpt_info["path"],
            stage1_epoch=pipeline.stage1_ckpt_info["epoch"],
            stage2_checkpoint=pipeline.stage2_ckpt_info["path"],
            stage2_epoch=pipeline.stage2_ckpt_info["epoch"],
            device=str(pipeline.device),
            stage1_sha256=pipeline.stage1_ckpt_info.get("sha256"),
            stage2_sha256=pipeline.stage2_ckpt_info.get("sha256"),
        ),
        visualizations=Visualizations(
            original_pre=_encode_png_b64(pre_arr),
            original_post=_encode_png_b64(post_arr),
            building_overlay=_encode_png_b64(building_ov),
            damage_overlay=_encode_png_b64(damage_ov),
            combined_overlay=_encode_png_b64(combined_ov),
            change_map=change_map_b64,
            change_regions_overlay=change_regions_overlay_b64,
        ),
        change_analysis=ChangeAnalysis(**change_stats),
        severity=SeverityAssessment(**severity_stats),
        building_assessment=BuildingAssessment(**building_stats),
        zone_assessment=ZoneAssessment(**zone_stats),
    )
