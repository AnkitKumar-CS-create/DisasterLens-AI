"""Run the two-stage inference pipeline on a handful of hand-picked real
validation tiles (mix of damage severities) as a sanity check before
building an application around the model. Read-only w.r.t. the dataset,
split, and checkpoints - only writes to the given output directory.

Usage:
    python src/inference/validate_sample_tiles.py --output <dir>
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from PIL import Image

from inference.pipeline import DAMAGE_CLASS_NAMES, TwoStageInferencePipeline, load_image
from inference.visualize import make_building_overlay, make_damage_overlay as make_overlay

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = PROJECT_ROOT / "data" / "raw" / "train"
SPLIT_CSV = PROJECT_ROOT / "splits" / "train_val_split.csv"

# (disaster, tile_id): chosen to span no/low damage -> mixed minor/major ->
# major-dominant -> destroyed-dominant -> all 4 damage classes present.
# Selected by scanning val-split post_target class histograms (read-only).
SAMPLE_TILES = [
    ("mexico-earthquake", "00000120"),  # dense intact buildings, 0 damage pixels
    ("hurricane-harvey", "00000001"),  # no-damage + minor + major mix
    ("hurricane-michael", "00000404"),  # major-damage dominant
    ("santa-rosa-wildfire", "00000344"),  # destroyed dominant
    ("hurricane-matthew", "00000302"),  # all 4 damage classes present
]


def load_split_row(disaster: str, tile_id: str) -> dict:
    with open(SPLIT_CSV) as f:
        for row in csv.DictReader(f):
            if row["disaster"] == disaster and row["tile_id"] == tile_id:
                if row["split"] != "val":
                    raise RuntimeError(f"{disaster}_{tile_id} is not in the val split")
                return row
    raise RuntimeError(f"{disaster}_{tile_id} not found in {SPLIT_CSV}")


def make_panel(pre_arr, building_ov, damage_ov, combined_ov) -> Image.Image:
    """2x2 readable panel: original / building localization / damage / combined."""
    imgs = [Image.fromarray(a) for a in (pre_arr, building_ov, damage_ov, combined_ov)]
    w, h = imgs[0].size
    panel = Image.new("RGB", (w * 2, h * 2))
    panel.paste(imgs[0], (0, 0))
    panel.paste(imgs[1], (w, 0))
    panel.paste(imgs[2], (0, h))
    panel.paste(imgs[3], (w, h))
    return panel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    pipeline = TwoStageInferencePipeline()
    print(f"Device: {pipeline.device}")
    print(f"Stage 1: {pipeline.stage1_ckpt_info['path']} (epoch {pipeline.stage1_ckpt_info['epoch']})")
    print(f"Stage 2: {pipeline.stage2_ckpt_info['path']} (epoch {pipeline.stage2_ckpt_info['epoch']})\n")

    summary = []
    for disaster, tile_id in SAMPLE_TILES:
        row = load_split_row(disaster, tile_id)
        pre_path = TRAIN_DIR / row["pre_image"]
        post_path = TRAIN_DIR / row["post_image"]

        pre_arr = load_image(pre_path)
        post_arr = load_image(post_path)

        t0 = time.time()
        result = pipeline.predict(pre_arr, post_arr)
        elapsed = time.time() - t0

        building_mask = result["building_mask"]
        damage_mask = result["damage_mask"]
        prob = result["building_prob_256"]
        logits = result["damage_logits_256"]
        has_nan_inf = bool(
            np.isnan(prob).any() or np.isinf(prob).any()
            or np.isnan(logits).any() or np.isinf(logits).any()
        )

        building_frac = float((building_mask == 1).mean())
        classes_present = sorted(int(c) for c in np.unique(damage_mask) if c != 0)
        class_names_present = [DAMAGE_CLASS_NAMES[c] for c in classes_present]

        tile_dir = out_root / f"{disaster}_{tile_id}"
        tile_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(building_mask, mode="L").save(tile_dir / "building_mask.png")
        Image.fromarray(damage_mask, mode="L").save(tile_dir / "damage_mask.png")

        b_ov = make_building_overlay(pre_arr, building_mask)
        d_ov = make_overlay(post_arr, damage_mask)
        combined = make_overlay(b_ov, damage_mask)
        Image.fromarray(d_ov).save(tile_dir / "damage_overlay.png")
        panel = make_panel(post_arr, b_ov, d_ov, combined)
        panel.save(tile_dir / "panel.png")

        row_summary = {
            "tile": f"{disaster}_{tile_id}",
            "pre_file": str(row["pre_image"]),
            "post_file": str(row["post_image"]),
            "building_frac": building_frac,
            "classes_present": class_names_present,
            "building_mask_unique": sorted(int(v) for v in np.unique(building_mask)),
            "damage_mask_unique": sorted(int(v) for v in np.unique(damage_mask)),
            "inference_time_sec": elapsed,
            "nan_inf": has_nan_inf,
        }
        summary.append(row_summary)

        print(f"=== {disaster}_{tile_id} ===")
        print(f"  pre:  {row['pre_image']}")
        print(f"  post: {row['post_image']}")
        print(f"  building pixel fraction: {building_frac:.4f}")
        print(f"  damage classes present: {class_names_present}")
        print(f"  building_mask unique: {row_summary['building_mask_unique']}")
        print(f"  damage_mask unique: {row_summary['damage_mask_unique']}")
        print(f"  inference time: {elapsed:.3f}s")
        print(f"  NaN/Inf: {has_nan_inf}")
        print(f"  saved -> {tile_dir}\n")

    print(f"Done. {len(summary)} tiles written under {out_root}")


if __name__ == "__main__":
    main()
