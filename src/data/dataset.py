"""PyTorch Dataset for xBD building localization + damage classification.

Reads the catalog/source-scene-group split manifest
(splits/train_val_split.csv) and loads pre/post image pairs with their
corresponding target masks directly from data/raw/train, without copying
any files. Both stage-1 (localization) and stage-2 (damage) training loops
pull from this single dataset so pre/post image and mask I/O + augmentation
stay synchronized.
"""

import csv
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from data.transforms import build_transform

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = PROJECT_ROOT / "data" / "raw" / "train"
SPLIT_CSV = PROJECT_ROOT / "splits" / "train_val_split.csv"


def load_split_rows(split: str, csv_path: Path = SPLIT_CSV) -> list[dict]:
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")
    with open(csv_path) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    if not rows:
        raise RuntimeError(f"No rows found for split={split!r} in {csv_path}")
    return rows


class XBDDataset(Dataset):
    def __init__(
        self,
        split: str,
        img_size: int = 256,
        augment: bool = False,
        csv_path: Path = SPLIT_CSV,
        seed: int | None = None,
    ):
        self.rows = load_split_rows(split, csv_path)
        self.img_size = img_size
        self.transform = build_transform(img_size, augment, seed=seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        pre_image = np.array(Image.open(TRAIN_DIR / row["pre_image"]).convert("RGB"))
        post_image = np.array(Image.open(TRAIN_DIR / row["post_image"]).convert("RGB"))
        pre_mask = np.array(Image.open(TRAIN_DIR / row["pre_target"]))  # {0,1}
        post_mask = np.array(Image.open(TRAIN_DIR / row["post_target"]))  # {0..4}

        out = self.transform(
            image=pre_image,
            post_image=post_image,
            pre_mask=pre_mask,
            post_mask=post_mask,
        )

        return {
            "pre_image": out["image"],
            "post_image": out["post_image"],
            "pre_mask": out["pre_mask"].long(),
            "post_mask": out["post_mask"].long(),
            "disaster": row["disaster"],
            "tile_id": row["tile_id"],
        }
