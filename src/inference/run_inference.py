"""CLI test script for the two-stage inference pipeline.

Usage:
    python src/inference/run_inference.py --pre <path> --post <path> --output <dir>

Saves building_mask.png (raw {0,1} values), damage_mask.png (raw {0..4}
values), and overlay.png (a human-viewable color overlay on the
post-disaster image) into --output.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

from inference.pipeline import DAMAGE_CLASS_NAMES, TwoStageInferencePipeline, load_image
from inference.visualize import make_damage_overlay as make_overlay


def main():
    parser = argparse.ArgumentParser(description="Run the two-stage DisasterVision inference pipeline.")
    parser.add_argument("--pre", required=True, help="Path to pre-disaster image")
    parser.add_argument("--post", required=True, help="Path to post-disaster image")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--building-threshold", type=float, default=0.5)
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipeline = TwoStageInferencePipeline(building_threshold=args.building_threshold)
    print(f"Device: {pipeline.device}")
    print(f"Stage 1 checkpoint: {pipeline.stage1_ckpt_info['path']} "
          f"(epoch {pipeline.stage1_ckpt_info['epoch']})")
    print(f"Stage 2 checkpoint: {pipeline.stage2_ckpt_info['path']} "
          f"(epoch {pipeline.stage2_ckpt_info['epoch']})")

    pre_arr = load_image(args.pre)
    post_arr = load_image(args.post)
    print(f"pre image:  {args.pre}  shape={pre_arr.shape}")
    print(f"post image: {args.post}  shape={post_arr.shape}")

    t0 = time.time()
    result = pipeline.predict(pre_arr, post_arr)
    elapsed = time.time() - t0
    print(f"Inference time: {elapsed:.2f}s")

    building_mask = result["building_mask"]
    damage_mask = result["damage_mask"]
    print(f"building_mask shape={building_mask.shape} unique={np.unique(building_mask).tolist()}")
    print(f"damage_mask   shape={damage_mask.shape} unique={np.unique(damage_mask).tolist()}")

    building_path = out_dir / "building_mask.png"
    damage_path = out_dir / "damage_mask.png"
    overlay_path = out_dir / "overlay.png"

    Image.fromarray(building_mask, mode="L").save(building_path)
    Image.fromarray(damage_mask, mode="L").save(damage_path)
    overlay = make_overlay(post_arr, damage_mask)
    Image.fromarray(overlay, mode="RGB").save(overlay_path)

    print(f"\nSaved: {building_path}")
    print(f"Saved: {damage_path}")
    print(f"Saved: {overlay_path}")

    counts = {DAMAGE_CLASS_NAMES[c]: int((damage_mask == c).sum()) for c in range(5)}
    print(f"\nDamage class pixel counts: {counts}")


if __name__ == "__main__":
    main()
