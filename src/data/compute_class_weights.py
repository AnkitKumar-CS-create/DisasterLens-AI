"""Compute per-class pixel-frequency weights from the TRAIN split only.

Restricting to the train split avoids leaking validation-set pixel
statistics into loss weighting. Two weight sets are produced:

  - stage1_pos_weight: BCE pos_weight for building-vs-background,
    from pre-disaster target masks (binary: 0=background, 1=building).
  - stage2_class_weights: inverse-sqrt-frequency weights (normalized to
    mean 1) for the 5-class damage segmentation head, from post-disaster
    target masks (0=background, 1=no-damage, 2=minor, 3=major, 4=destroyed).
    Sqrt dampening avoids the extreme weight ratios raw inverse-frequency
    would produce on classes this rare (destroyed = 0.16% of all pixels).

Usage:
    python src/data/compute_class_weights.py
"""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = PROJECT_ROOT / "data" / "raw" / "train"
SPLIT_CSV = PROJECT_ROOT / "splits" / "train_val_split.csv"
OUT_JSON = PROJECT_ROOT / "docs" / "class_weights.json"

DAMAGE_CLASS_NAMES = ["background", "no-damage", "minor-damage", "major-damage", "destroyed"]


def main():
    with open(SPLIT_CSV) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    if not rows:
        raise RuntimeError(f"No train rows found in {SPLIT_CSV}")

    pre_hist = Counter()
    post_hist = Counter()
    for i, r in enumerate(rows):
        pre_arr = np.array(Image.open(TRAIN_DIR / r["pre_target"]))
        post_arr = np.array(Image.open(TRAIN_DIR / r["post_target"]))
        v, c = np.unique(pre_arr, return_counts=True)
        for val, cnt in zip(v.tolist(), c.tolist()):
            pre_hist[val] += cnt
        v, c = np.unique(post_arr, return_counts=True)
        for val, cnt in zip(v.tolist(), c.tolist()):
            post_hist[val] += cnt
        if (i + 1) % 500 == 0:
            print(f"  processed {i + 1}/{len(rows)} train tiles")

    bg = pre_hist.get(0, 0)
    building = pre_hist.get(1, 0)
    stage1_pos_weight_raw = bg / building if building else 1.0
    # sqrt-dampened, matching stage2's inverse-sqrt-frequency approach -
    # raw inverse frequency (16.58) caused excessive over-prediction (high
    # recall, low precision) in the first short training run.
    stage1_pos_weight = stage1_pos_weight_raw**0.5

    total = sum(post_hist.values())
    freqs = np.array([post_hist.get(i, 0) / total for i in range(5)])
    raw_weights = 1.0 / np.sqrt(freqs + 1e-8)
    stage2_class_weights = (raw_weights / raw_weights.mean()).tolist()

    out = {
        "computed_from": "train split only (splits/train_val_split.csv), "
        "pixel counts from data/raw/train/targets",
        "num_train_tiles": len(rows),
        "stage1_pre_disaster_pixel_hist": {"background": bg, "building": building},
        "stage1_pos_weight_raw": stage1_pos_weight_raw,
        "stage1_pos_weight": stage1_pos_weight,
        "stage2_post_disaster_pixel_hist": {
            DAMAGE_CLASS_NAMES[i]: post_hist.get(i, 0) for i in range(5)
        },
        "stage2_class_weights": {
            DAMAGE_CLASS_NAMES[i]: stage2_class_weights[i] for i in range(5)
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {OUT_JSON}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
