"""Minimal two-stage inference smoke test on one real validation tile.

Loads checkpoints/stage1/best.pt and checkpoints/stage2/best.pt into the
current model definitions, runs one tile from splits/train_val_split.csv
(split="val") through both stages, and reports output shapes/dtypes/value
ranges. Does not train, does not modify data/raw or the split.

Usage:
    python src/inference/smoke_test.py
"""

from pathlib import Path

import torch

from data.dataset import XBDDataset
from models.siamese_unet import SiameseUNet
from models.unet import build_localization_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGE1_CKPT = PROJECT_ROOT / "checkpoints" / "stage1" / "best.pt"
STAGE2_CKPT = PROJECT_ROOT / "checkpoints" / "stage2" / "best.pt"
IMG_SIZE = 256


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    print("WARNING: MPS not available, falling back to CPU")
    return torch.device("cpu")


def main():
    device = get_device()
    print(f"Using device: {device}\n")

    # --- Load checkpoints into current model definitions ---
    stage1_ckpt = torch.load(STAGE1_CKPT, map_location="cpu", weights_only=False)
    stage1_model = build_localization_model()
    result1 = stage1_model.load_state_dict(stage1_ckpt["model_state_dict"], strict=True)
    stage1_model.to(device).eval()
    print(f"Stage 1 checkpoint: {STAGE1_CKPT}")
    print(f"  epoch={stage1_ckpt['epoch']} val_dice={stage1_ckpt['val_metrics']['dice_f1']:.4f} "
          f"config={stage1_ckpt['config']}")
    print(f"  load_state_dict: {result1}\n")

    stage2_ckpt = torch.load(STAGE2_CKPT, map_location="cpu", weights_only=False)
    stage2_model = SiameseUNet(num_classes=5)
    result2 = stage2_model.load_state_dict(stage2_ckpt["model_state_dict"], strict=True)
    stage2_model.to(device).eval()
    print(f"Stage 2 checkpoint: {STAGE2_CKPT}")
    print(f"  epoch={stage2_ckpt['epoch']} val_macro_f1={stage2_ckpt['val_metrics']['macro_f1']:.4f} "
          f"config={stage2_ckpt['config']}")
    print(f"  load_state_dict: {result2}\n")

    # --- One real validation tile, no augmentation, same resolution as training ---
    val_ds = XBDDataset(split="val", img_size=IMG_SIZE, augment=False)
    sample = val_ds[0]
    print(f"Validation tile: {sample['disaster']}_{sample['tile_id']}")
    print(f"  pre_image  shape={tuple(sample['pre_image'].shape)} dtype={sample['pre_image'].dtype}")
    print(f"  post_image shape={tuple(sample['post_image'].shape)} dtype={sample['post_image'].dtype}\n")

    pre_image = sample["pre_image"].unsqueeze(0).to(device)
    post_image = sample["post_image"].unsqueeze(0).to(device)

    # --- Stage 1: building localization ---
    with torch.no_grad():
        stage1_logits = stage1_model(pre_image)
        stage1_probs = torch.sigmoid(stage1_logits)
    print(f"Stage 1 output: logits shape={tuple(stage1_logits.shape)} dtype={stage1_logits.dtype}")
    print(f"  logits range=[{stage1_logits.min().item():.4f}, {stage1_logits.max().item():.4f}]")
    print(f"  sigmoid(probs) range=[{stage1_probs.min().item():.4f}, {stage1_probs.max().item():.4f}]")
    predicted_building_frac = (stage1_probs > 0.5).float().mean().item()
    print(f"  predicted building-pixel fraction (>0.5): {predicted_building_frac:.4f}\n")

    # --- Stage 2: damage classification ---
    with torch.no_grad():
        stage2_logits = stage2_model(pre_image, post_image)
        stage2_probs = torch.softmax(stage2_logits, dim=1)
        stage2_pred = stage2_logits.argmax(dim=1)
    print(f"Stage 2 output: logits shape={tuple(stage2_logits.shape)} dtype={stage2_logits.dtype}")
    print(f"  logits range=[{stage2_logits.min().item():.4f}, {stage2_logits.max().item():.4f}]")
    print(f"  softmax(probs) range=[{stage2_probs.min().item():.4f}, {stage2_probs.max().item():.4f}], "
          f"sums to 1 per-pixel: {torch.allclose(stage2_probs.sum(dim=1), torch.ones_like(stage2_probs[:, 0]), atol=1e-4)}")
    print(f"  argmax predicted class value range=[{stage2_pred.min().item()}, {stage2_pred.max().item()}]")
    print(f"  predicted class pixel counts: {torch.bincount(stage2_pred.flatten(), minlength=5).tolist()}\n")

    print("TWO-STAGE INFERENCE SMOKE TEST: SUCCEEDED")


if __name__ == "__main__":
    main()
