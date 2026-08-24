"""Shared visualization helpers for the two-stage inference pipeline.

Used by the CLI scripts (run_inference.py, validate_sample_tiles.py) and
the FastAPI backend (api/service.py) so overlay rendering logic exists in
exactly one place.
"""

import cv2
import numpy as np

DAMAGE_CLASS_COLORS = {
    1: (34, 139, 34),  # no-damage: green
    2: (240, 210, 40),  # minor-damage: yellow
    3: (255, 140, 0),  # major-damage: orange
    4: (220, 20, 20),  # destroyed: red
}

BUILDING_COLOR = (30, 100, 240)  # blue

# Change-map palette: distinct from DAMAGE_CLASS_COLORS' "no-damage" green,
# since this map is specifically about change vs. no-change, not raw
# per-class damage. Minor/major/destroyed reuse the same severity colors
# as the existing damage overlay for consistency across the two legends.
CHANGE_MAP_COLORS = {
    "unchanged": (20, 184, 166),  # teal - building present, no visible change
    1: (20, 184, 166),  # no-damage -> unchanged
    2: (240, 210, 40),  # minor-damage
    3: (255, 140, 0),  # major-damage
    4: (220, 20, 20),  # destroyed
    "unclassified": (156, 163, 175),  # gray - Stage 1/Stage 2 disagreement
}


def make_damage_overlay(base_arr: np.ndarray, damage_mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend per-class damage colors onto base_arr wherever damage_mask has a
    non-background class. base_arr is typically the post-disaster image."""
    overlay = base_arr.copy().astype(np.float32)
    for cls, color in DAMAGE_CLASS_COLORS.items():
        m = damage_mask == cls
        if not m.any():
            continue
        color_arr = np.array(color, dtype=np.float32)
        overlay[m] = (1 - alpha) * overlay[m] + alpha * color_arr
    return overlay.clip(0, 255).astype(np.uint8)


def make_building_overlay(base_arr: np.ndarray, building_mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a single blue tint onto base_arr wherever building_mask == 1.
    base_arr is typically the pre-disaster image."""
    overlay = base_arr.copy().astype(np.float32)
    m = building_mask == 1
    color_arr = np.array(BUILDING_COLOR, dtype=np.float32)
    overlay[m] = (1 - alpha) * overlay[m] + alpha * color_arr
    return overlay.clip(0, 255).astype(np.uint8)


def make_change_map(
    post_arr: np.ndarray,
    building_mask: np.ndarray,
    damage_mask: np.ndarray,
    alpha: float = 0.55,
    dim_factor: float = 0.35,
) -> np.ndarray:
    """Before/after change visualization, constrained to detected building
    area so irrelevant background differences don't dominate.

    - Pixels outside building_mask are dimmed (kept for spatial context,
      de-emphasized so the eye goes to the buildings).
    - Building pixels Stage 2 calls no-damage are tinted teal ("unchanged").
    - Building pixels Stage 2 calls minor/major/destroyed are tinted with
      the same severity colors used in the damage overlay ("changed").
    - Building pixels Stage 2 calls background (Stage 1/Stage 2 disagree)
      are tinted a neutral gray ("unclassified") rather than silently
      dropped, so the disagreement is visible rather than hidden.
    """
    base = post_arr.astype(np.float32)
    out = base * dim_factor

    building_bool = building_mask == 1
    out[building_bool] = base[building_bool]

    def tint(mask_bool: np.ndarray, color: tuple) -> None:
        if not mask_bool.any():
            return
        color_arr = np.array(color, dtype=np.float32)
        out[mask_bool] = (1 - alpha) * out[mask_bool] + alpha * color_arr

    tint(building_bool & (damage_mask == 1), CHANGE_MAP_COLORS[1])
    tint(building_bool & (damage_mask == 2), CHANGE_MAP_COLORS[2])
    tint(building_bool & (damage_mask == 3), CHANGE_MAP_COLORS[3])
    tint(building_bool & (damage_mask == 4), CHANGE_MAP_COLORS[4])
    tint(building_bool & (damage_mask == 0), CHANGE_MAP_COLORS["unclassified"])

    return out.clip(0, 255).astype(np.uint8)


def draw_region_outlines(base_arr: np.ndarray, regions: list[dict]) -> np.ndarray:
    """Draw a labeled bounding-box outline for each change region (Sprint 1,
    see inference/change_regions.py) onto base_arr - typically the array
    already produced by make_change_map(), so the result carries both the
    per-pixel tint and discrete, numbered region boundaries.

    Pure OpenCV drawing, no new model inference. Each region's outline
    color matches CHANGE_MAP_COLORS for its status (teal=unchanged,
    yellow/orange/red=affected severity, gray=unclassified), consistent
    with the existing change-map legend.
    """
    out = base_arr.copy()
    status_color = {
        "unchanged": CHANGE_MAP_COLORS["unchanged"],
        "unclassified": CHANGE_MAP_COLORS["unclassified"],
    }
    dominant_class_to_index = {"no-damage": 1, "minor-damage": 2, "major-damage": 3, "destroyed": 4}

    for region in regions:
        x, y, w, h = region["bbox"]
        if region["status"] == "affected":
            color = CHANGE_MAP_COLORS[dominant_class_to_index[region["dominant_class"]]]
        else:
            color = status_color[region["status"]]
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness=2)
        label = str(region["region_id"])
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = max(th + 4, y - 4)
        cv2.rectangle(out, (x, label_y - th - 4), (x + tw + 6, label_y + 2), color, thickness=-1)
        cv2.putText(
            out, label, (x + 3, label_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (10, 10, 10), 1, cv2.LINE_AA
        )

    return out
