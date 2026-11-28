"""Reusable two-stage inference pipeline: building localization + damage
classification, from trained checkpoints (checkpoints/stage1/best.pt,
checkpoints/stage2/best.pt).

Stage 1: pre-disaster image -> building probability -> binary building mask
Stage 2: pre + post images  -> 5-class damage prediction (argmax)

Preprocessing (resize to the checkpoint's training resolution + ImageNet
normalization) reuses src/data/transforms.py's build_transform(augment=False)
so inference matches validation preprocessing exactly. Predictions are
produced as discrete masks at the internal resolution first, then resized
back to the original image dimensions with nearest-neighbor interpolation -
bilinear would blend adjacent class indices into meaningless intermediate
values, which is invalid for a discrete class mask.
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from data.transforms import build_transform
from inference.checkpoints import load_checkpoint
from models.siamese_unet import SiameseUNet
from models.unet import build_localization_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STAGE1_CKPT = PROJECT_ROOT / "checkpoints" / "stage1" / "best.pt"
DEFAULT_STAGE2_CKPT = PROJECT_ROOT / "checkpoints" / "stage2" / "best.pt"
DEFAULT_CALIBRATION_REPORT = PROJECT_ROOT / "docs" / "calibration_report.json"

DAMAGE_CLASS_NAMES = ["background", "no-damage", "minor-damage", "major-damage", "destroyed"]


def _load_calibration(path: Path, stage2_sha256: str | None = None) -> dict:
    """Sprint 7: post-hoc temperature-scaling calibration (see
    inference/calibrate_confidence.py), fit against the real validation
    split - small JSON metadata alongside the checkpoints, not part of the
    model itself. A missing, unreadable, or malformed file degrades
    gracefully to temperature=1.0 (no calibration effect - identical to
    pre-Sprint-7 raw confidence) rather than raising, the same
    available/message pattern used throughout the API - deliberately
    broad except: this is an optional enhancement layered on top of a
    fully-functional pipeline, so nothing about it should ever be able to
    take down pipeline startup (e.g. a Docker bind-mount pointed at a
    not-yet-generated report, or a report truncated by a concurrent
    rewrite, must never crash the whole app)."""
    try:
        with open(path) as f:
            report = json.load(f)
        temperature = float(report["temperature"])
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Invalid calibration temperature")
        if stage2_sha256 is not None and report.get("stage2_sha256") != stage2_sha256:
            raise ValueError("Calibration does not match the loaded Stage 2 checkpoint")
        return {"available": True, "temperature": temperature, "report": report}
    except (OSError, ValueError, KeyError, TypeError):
        return {"available": False, "temperature": 1.0, "report": None}


def get_device() -> torch.device:
    """MPS (Apple Silicon) > CUDA > CPU, in that order of preference."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_image(image) -> np.ndarray:
    """Accepts a file path (str/Path) or an already-loaded RGB numpy array."""
    if isinstance(image, (str, Path)):
        return np.array(Image.open(image).convert("RGB"))
    if isinstance(image, np.ndarray):
        return image
    raise TypeError(f"Expected a file path or numpy array, got {type(image)}")


class TwoStageInferencePipeline:
    def __init__(
        self,
        stage1_ckpt: Path = DEFAULT_STAGE1_CKPT,
        stage2_ckpt: Path = DEFAULT_STAGE2_CKPT,
        device: torch.device | None = None,
        img_size: int = 256,
        building_threshold: float = 0.5,
        calibration_report: Path = DEFAULT_CALIBRATION_REPORT,
    ):
        self.device = device or get_device()
        self.img_size = img_size
        self.building_threshold = building_threshold
        self.transform = build_transform(img_size, augment=False)

        stage1_state, stage1_sha256 = load_checkpoint(stage1_ckpt)
        self.stage1_model = build_localization_model(encoder_weights=None)
        self.stage1_model.load_state_dict(stage1_state["model_state_dict"], strict=True)
        self.stage1_model.to(self.device).eval()
        self.stage1_ckpt_info = {
            "path": Path(stage1_ckpt).name,
            "sha256": stage1_sha256,
            "epoch": stage1_state["epoch"],
            "val_metrics": stage1_state["val_metrics"],
        }

        stage2_state, stage2_sha256 = load_checkpoint(stage2_ckpt)
        self.stage2_calibration = _load_calibration(calibration_report, stage2_sha256)
        self.stage2_model = SiameseUNet(num_classes=5, encoder_weights=None)
        self.stage2_model.load_state_dict(stage2_state["model_state_dict"], strict=True)
        self.stage2_model.to(self.device).eval()
        self.stage2_ckpt_info = {
            "path": Path(stage2_ckpt).name,
            "sha256": stage2_sha256,
            "epoch": stage2_state["epoch"],
            "val_metrics": stage2_state["val_metrics"],
        }

    @torch.no_grad()
    def predict(self, pre_image, post_image, building_threshold: float | None = None) -> dict:
        """pre_image / post_image: file path or RGB numpy array (H,W,3).

        Returns a dict with, at the ORIGINAL input resolution:
          - building_mask: uint8 array, values in {0,1}
          - damage_mask: uint8 array, values in {0,1,2,3,4}
        plus the raw (256x256) probability/logit tensors for advanced use.
        """
        threshold = self.building_threshold if building_threshold is None else building_threshold

        pre_arr = load_image(pre_image)
        post_arr = load_image(post_image)
        if pre_arr.shape != post_arr.shape:
            raise ValueError(
                f"pre/post image shape mismatch: {pre_arr.shape} vs {post_arr.shape}"
            )
        orig_h, orig_w = pre_arr.shape[:2]

        transformed = self.transform(image=pre_arr, post_image=post_arr)
        pre_tensor = transformed["image"].unsqueeze(0).to(self.device)
        post_tensor = transformed["post_image"].unsqueeze(0).to(self.device)

        # --- Stage 1: building localization (pre-disaster image only) ---
        stage1_logits = self.stage1_model(pre_tensor)
        building_prob = torch.sigmoid(stage1_logits)[0, 0]  # (img_size, img_size)
        building_mask_small = (building_prob > threshold).to(torch.uint8).cpu().numpy()

        # --- Stage 2: damage classification (pre + post pair) ---
        stage2_logits = self.stage2_model(pre_tensor, post_tensor)
        damage_mask_small = stage2_logits.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()

        # Threshold/argmax first (discrete), THEN resize - nearest-neighbor
        # only, to avoid inventing fractional class values via interpolation.
        building_mask = cv2.resize(
            building_mask_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
        )
        damage_mask = cv2.resize(
            damage_mask_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
        )

        return {
            "building_mask": building_mask,
            "damage_mask": damage_mask,
            "orig_size": (orig_h, orig_w),
            "building_threshold": threshold,
            "building_prob_256": building_prob.cpu().numpy(),
            "damage_logits_256": stage2_logits[0].cpu().numpy(),
        }
