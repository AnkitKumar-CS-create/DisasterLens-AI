"""Unit tests for inference/uncertainty.py - pure numpy/OpenCV, no model/
API involved, run against synthetic logits/masks with known, hand-computed
expected values (same style as test_change_regions.py /
test_building_extraction.py)."""

import numpy as np
import pytest

from inference.uncertainty import (
    AMBIGUOUS_MARGIN_THRESHOLD,
    CONFIDENCE_LEVEL_THRESHOLDS,
    attach_confidence_to_buildings,
    compute_calibrated_max_prob,
    compute_pixel_uncertainty,
    confidence_level,
    resize_pixel_uncertainty,
)

# ---------- compute_pixel_uncertainty ----------


def test_peaked_logits_yield_high_confidence_low_entropy():
    logits = np.zeros((5, 1, 1))
    logits[3, 0, 0] = 5.0  # class 3 (major-damage) strongly dominant

    result = compute_pixel_uncertainty(logits)

    assert result["max_prob"][0, 0] == pytest.approx(0.97376, abs=1e-4)
    assert result["margin"][0, 0] == pytest.approx(0.96719, abs=1e-4)
    assert result["entropy"][0, 0] == pytest.approx(0.09806, abs=1e-4)


def test_uniform_logits_yield_low_confidence_high_entropy():
    logits = np.zeros((5, 1, 1))  # all classes tied -> uniform softmax

    result = compute_pixel_uncertainty(logits)

    assert result["max_prob"][0, 0] == pytest.approx(0.2, abs=1e-6)
    assert result["margin"][0, 0] == pytest.approx(0.0, abs=1e-6)
    assert result["entropy"][0, 0] == pytest.approx(1.0, abs=1e-6)  # maximal, normalized


def test_two_close_classes_yield_small_margin():
    # class 1 and class 2 nearly tied, well ahead of the rest.
    logits = np.array([[[-10.0]], [[2.0]], [[1.9]], [[-10.0]], [[-10.0]]])

    result = compute_pixel_uncertainty(logits)

    assert result["margin"][0, 0] < AMBIGUOUS_MARGIN_THRESHOLD
    assert result["top2_class_idx"][0, 0] == 2  # class 2 is the runner-up


# ---------- compute_calibrated_max_prob (Sprint 7) ----------


def test_temperature_1_reproduces_raw_max_prob():
    logits = np.array([[[-10.0]], [[2.0]], [[1.9]], [[-10.0]], [[-10.0]]])

    raw = compute_pixel_uncertainty(logits)["max_prob"]
    calibrated = compute_calibrated_max_prob(logits, temperature=1.0)

    assert calibrated[0, 0] == pytest.approx(raw[0, 0])


def test_temperature_greater_than_1_flattens_and_lowers_max_prob():
    logits = np.zeros((5, 1, 1))
    logits[3, 0, 0] = 5.0  # class 3 strongly dominant, like the peaked-logits test above

    raw = compute_pixel_uncertainty(logits)["max_prob"][0, 0]
    calibrated = compute_calibrated_max_prob(logits, temperature=2.0)[0, 0]

    # T > 1 divides logits before softmax, softening (never sharpening) the
    # distribution - max_prob can only decrease, never increase.
    assert calibrated < raw
    assert calibrated == pytest.approx(0.752819, abs=1e-4)


def test_temperature_scaling_never_changes_argmax():
    # Guo et al.: dividing all logits by a positive scalar cannot change
    # which class has the highest logit/probability.
    logits = np.random.RandomState(0).randn(5, 3, 3) * 3
    raw_argmax = logits.argmax(axis=0)

    for t in (0.3, 1.0, 5.0):
        scaled_argmax = (logits / t).argmax(axis=0)
        assert np.array_equal(scaled_argmax, raw_argmax)


# ---------- confidence_level ----------


@pytest.mark.parametrize(
    "confidence,expected",
    [
        (0.0, "LOW"),
        (0.49, "LOW"),
        (0.499999, "LOW"),
        (0.50, "MEDIUM"),
        (0.79, "MEDIUM"),
        (0.80, "HIGH"),
        (1.0, "HIGH"),
    ],
)
def test_confidence_level_boundaries(confidence, expected):
    assert confidence_level(confidence) == expected
    # boundaries must match the documented, echoed-back threshold constants
    assert CONFIDENCE_LEVEL_THRESHOLDS["LOW"] == 0.50
    assert CONFIDENCE_LEVEL_THRESHOLDS["MEDIUM"] == 0.80


# ---------- resize_pixel_uncertainty ----------


def test_resize_pixel_uncertainty_nearest_neighbor_blocks():
    small = {"max_prob": np.array([[0.1, 0.9], [0.3, 0.7]], dtype=np.float32)}

    resized = resize_pixel_uncertainty(small, orig_h=4, orig_w=4)

    arr = resized["max_prob"]
    assert arr.shape == (4, 4)
    assert np.all(arr[0:2, 0:2] == pytest.approx(0.1))
    assert np.all(arr[0:2, 2:4] == pytest.approx(0.9))
    assert np.all(arr[2:4, 0:2] == pytest.approx(0.3))
    assert np.all(arr[2:4, 2:4] == pytest.approx(0.7))


# ---------- attach_confidence_to_buildings ----------


def _make_building(damage_class, status, mask_shape=(4, 4)):
    return {
        "bbox": [0, 0, mask_shape[1], mask_shape[0]],
        "damage_class": damage_class,
        "status": status,
        "_pixel_mask_crop": np.ones(mask_shape, dtype=bool),
    }


def _uniform_pixel_uncertainty(shape, max_prob, margin, entropy, top2_idx):
    return {
        "max_prob": np.full(shape, max_prob, dtype=np.float32),
        "margin": np.full(shape, margin, dtype=np.float32),
        "entropy": np.full(shape, entropy, dtype=np.float32),
        "top2_class_idx": np.full(shape, top2_idx, dtype=np.int64),
    }


def test_high_confidence_unambiguous_non_severe_needs_no_review():
    building = _make_building("destroyed", "affected")
    pu = _uniform_pixel_uncertainty((4, 4), max_prob=0.9, margin=0.8, entropy=0.1, top2_idx=1)

    [b] = attach_confidence_to_buildings([building], pu)

    assert b["confidence"] == pytest.approx(0.9)
    assert b["confidence_level"] == "HIGH"
    assert b["mean_margin"] == pytest.approx(0.8)
    assert b["mean_entropy"] == pytest.approx(0.1)
    assert b["alternative_class"] == "no-damage"
    assert b["review_required"] is False
    assert b["review_reasons"] == []
    assert "_pixel_mask_crop" not in b


def test_low_confidence_triggers_review():
    building = _make_building("no-damage", "unchanged")
    pu = _uniform_pixel_uncertainty((4, 4), max_prob=0.3, margin=0.2, entropy=0.6, top2_idx=2)

    [b] = attach_confidence_to_buildings([building], pu)

    assert b["confidence_level"] == "LOW"
    assert b["review_required"] is True
    assert b["review_reasons"] == ["low_confidence"]


def test_ambiguous_margin_alone_triggers_review():
    building = _make_building("no-damage", "unchanged")
    pu = _uniform_pixel_uncertainty((4, 4), max_prob=0.85, margin=0.05, entropy=0.4, top2_idx=2)

    [b] = attach_confidence_to_buildings([building], pu)

    assert b["confidence_level"] == "HIGH"
    assert b["review_required"] is True
    assert b["review_reasons"] == ["ambiguous_margin"]


def test_severe_damage_with_medium_confidence_triggers_review():
    building = _make_building("destroyed", "affected")
    pu = _uniform_pixel_uncertainty((4, 4), max_prob=0.65, margin=0.5, entropy=0.3, top2_idx=3)

    [b] = attach_confidence_to_buildings([building], pu)

    assert b["confidence_level"] == "MEDIUM"
    assert b["review_required"] is True
    assert b["review_reasons"] == ["severe_damage_uncertain"]


def test_severe_damage_with_high_confidence_does_not_trigger_that_reason():
    building = _make_building("destroyed", "affected")
    pu = _uniform_pixel_uncertainty((4, 4), max_prob=0.9, margin=0.8, entropy=0.1, top2_idx=3)

    [b] = attach_confidence_to_buildings([building], pu)

    assert "severe_damage_uncertain" not in b["review_reasons"]


def test_stage_disagreement_alone_triggers_review():
    building = _make_building("background", "unclassified")
    pu = _uniform_pixel_uncertainty((4, 4), max_prob=0.9, margin=0.8, entropy=0.1, top2_idx=1)

    [b] = attach_confidence_to_buildings([building], pu)

    assert b["review_required"] is True
    assert b["review_reasons"] == ["stage_disagreement"]


def test_calibrated_confidence_defaults_to_raw_confidence_when_omitted():
    building = _make_building("destroyed", "affected")
    pu = _uniform_pixel_uncertainty((4, 4), max_prob=0.9, margin=0.8, entropy=0.1, top2_idx=1)

    [b] = attach_confidence_to_buildings([building], pu)  # no calibrated_max_prob arg

    assert b["calibrated_confidence"] == b["confidence"] == pytest.approx(0.9)


def test_calibrated_confidence_uses_supplied_array_independent_of_raw():
    building = _make_building("destroyed", "affected")
    pu = _uniform_pixel_uncertainty((4, 4), max_prob=0.9, margin=0.8, entropy=0.1, top2_idx=1)
    calibrated_max_prob = np.full((4, 4), 0.6, dtype=np.float32)

    [b] = attach_confidence_to_buildings([building], pu, calibrated_max_prob)

    assert b["confidence"] == pytest.approx(0.9)  # raw, unaffected by calibration
    assert b["calibrated_confidence"] == pytest.approx(0.6)
    # thresholds/review logic must still be driven by raw confidence only
    assert b["confidence_level"] == "HIGH"
    assert b["review_required"] is False


def test_multiple_reasons_combine_in_documented_order():
    building = _make_building("destroyed", "affected")
    pu = _uniform_pixel_uncertainty((4, 4), max_prob=0.3, margin=0.05, entropy=0.9, top2_idx=2)

    [b] = attach_confidence_to_buildings([building], pu)

    # low_confidence (LOW level), ambiguous_margin (<0.15), and
    # severe_damage_uncertain (destroyed + not HIGH) all genuinely hold.
    assert b["review_reasons"] == ["low_confidence", "ambiguous_margin", "severe_damage_uncertain"]
