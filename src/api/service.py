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

from api.schemas import (
    BuildingResult,
    ChangeAnalysis,
    DamageClassResult,
    DamageResult,
    ImageInfo,
    ModelInfo,
    PredictResponse,
    SeverityAssessment,
    Visualizations,
)
from inference.change_analysis import compute_change_analysis
from inference.pipeline import DAMAGE_CLASS_NAMES, TwoStageInferencePipeline
from inference.severity import SEVERITY_LEVEL_THRESHOLDS, compute_severity
from inference.visualize import make_building_overlay, make_change_map, make_damage_overlay

logger = logging.getLogger("disastervision.api")


class InvalidImageError(ValueError):
    """Raised for any client-caused input problem (bad file, shape mismatch)."""


def _decode_image(raw: bytes, field_name: str) -> np.ndarray:
    try:
        return np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
    except UnidentifiedImageError as e:
        raise InvalidImageError(f"'{field_name}' is not a valid image file") from e
    except Exception as e:
        raise InvalidImageError(f"Could not decode '{field_name}': {e}") from e


def _encode_png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_inference(
    pipeline: TwoStageInferencePipeline,
    pre_bytes: bytes,
    post_bytes: bytes,
    building_threshold: float,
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

    # Change analysis (Feature 1) is derived entirely from building_mask +
    # damage_mask, already computed above for the existing stats/overlays.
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
        }

    change_map_b64 = None
    if change_stats["available"]:
        try:
            change_map_b64 = _encode_png_b64(make_change_map(post_arr, building_mask, damage_mask))
        except Exception:
            logger.exception("Change map rendering failed")
            change_map_b64 = None

    # Severity assessment (Feature 2) - same resilience contract as change
    # analysis above: a failure here degrades only this one field, never
    # the rest of the response.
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
        ),
        visualizations=Visualizations(
            original_pre=_encode_png_b64(pre_arr),
            original_post=_encode_png_b64(post_arr),
            building_overlay=_encode_png_b64(building_ov),
            damage_overlay=_encode_png_b64(damage_ov),
            combined_overlay=_encode_png_b64(combined_ov),
            change_map=change_map_b64,
        ),
        change_analysis=ChangeAnalysis(**change_stats),
        severity=SeverityAssessment(**severity_stats),
    )
