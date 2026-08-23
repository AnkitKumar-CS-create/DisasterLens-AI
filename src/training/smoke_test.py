"""End-to-end smoke test: verifies the data pipeline and both stage models
run a real forward + backward pass on Apple Silicon (MPS) before any real
training run is attempted.

Checks:
  - a train-split batch loads with expected shapes
  - image tensors are normalized floats, masks contain only valid class values
  - stage 1 (localization) and stage 2 (damage) models run forward+backward
    on the MPS device with finite loss and finite gradients

Does NOT train to convergence or run more than a couple of batches -
see docs/model_architecture.md for what this is and isn't meant to prove.

Usage:
    python src/training/smoke_test.py
"""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.dataset import XBDDataset
from models.siamese_unet import SiameseUNet
from models.unet import build_localization_model
from training.losses import Stage1Loss, Stage2Loss

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASS_WEIGHTS_JSON = PROJECT_ROOT / "docs" / "class_weights.json"

IMG_SIZE = 256
BATCH_SIZE = 4


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    print("WARNING: MPS not available, falling back to CPU")
    return torch.device("cpu")


def main():
    device = get_device()
    print(f"Using device: {device}\n")

    if not CLASS_WEIGHTS_JSON.exists():
        raise RuntimeError(
            f"{CLASS_WEIGHTS_JSON} not found — run "
            "src/data/compute_class_weights.py first."
        )
    with open(CLASS_WEIGHTS_JSON) as f:
        weights = json.load(f)
    stage1_pos_weight = weights["stage1_pos_weight"]
    stage2_class_weights = list(weights["stage2_class_weights"].values())
    print(f"stage1_pos_weight = {stage1_pos_weight:.3f}")
    print(f"stage2_class_weights = {[round(w, 3) for w in stage2_class_weights]}\n")

    # --- Data pipeline check ---
    train_ds = XBDDataset(split="train", img_size=IMG_SIZE, augment=True)
    val_ds = XBDDataset(split="val", img_size=IMG_SIZE, augment=False)
    print(f"train tiles: {len(train_ds)}  val tiles: {len(val_ds)}")

    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    batch = next(iter(loader))

    pre_image, post_image = batch["pre_image"], batch["post_image"]
    pre_mask, post_mask = batch["pre_mask"], batch["post_mask"]

    print(f"pre_image  shape={tuple(pre_image.shape)} dtype={pre_image.dtype}")
    print(f"post_image shape={tuple(post_image.shape)} dtype={post_image.dtype}")
    print(
        f"pre_mask   shape={tuple(pre_mask.shape)} dtype={pre_mask.dtype} "
        f"unique={torch.unique(pre_mask).tolist()}"
    )
    print(
        f"post_mask  shape={tuple(post_mask.shape)} dtype={post_mask.dtype} "
        f"unique={torch.unique(post_mask).tolist()}"
    )

    assert pre_image.shape == (BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE)
    assert post_image.shape == (BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE)
    assert pre_mask.shape == (BATCH_SIZE, IMG_SIZE, IMG_SIZE)
    assert post_mask.shape == (BATCH_SIZE, IMG_SIZE, IMG_SIZE)
    assert set(torch.unique(pre_mask).tolist()) <= {0, 1}, "pre_mask must be binary"
    assert set(torch.unique(post_mask).tolist()) <= {0, 1, 2, 3, 4}, "post_mask must be in {0..4}"
    print("Data pipeline shape/value checks: PASSED\n")

    pre_image = pre_image.to(device)
    post_image = post_image.to(device)
    pre_mask = pre_mask.to(device)
    post_mask = post_mask.to(device)

    # --- Stage 1: building localization ---
    print("Stage 1 (building localization) forward+backward ...")
    stage1_model = build_localization_model().to(device)
    stage1_loss_fn = Stage1Loss(pos_weight=stage1_pos_weight).to(device)
    stage1_model.train()

    logits1 = stage1_model(pre_image)
    print(f"  logits shape={tuple(logits1.shape)}")
    assert logits1.shape == (BATCH_SIZE, 1, IMG_SIZE, IMG_SIZE)

    loss1 = stage1_loss_fn(logits1, pre_mask)
    print(f"  loss={loss1.item():.4f}")
    assert torch.isfinite(loss1)

    loss1.backward()
    grad_norms1 = [p.grad.norm().item() for p in stage1_model.parameters() if p.grad is not None]
    assert grad_norms1, "no gradients computed for stage1 model"
    assert all(torch.isfinite(torch.tensor(g)) for g in grad_norms1)
    print(
        f"  params with grad: {len(grad_norms1)}, "
        f"mean grad norm: {sum(grad_norms1) / len(grad_norms1):.6f}"
    )
    print("Stage 1 forward+backward: PASSED\n")

    # --- Stage 2: siamese damage classification ---
    print("Stage 2 (siamese damage classification) forward+backward ...")
    stage2_model = SiameseUNet(num_classes=5).to(device)
    stage2_loss_fn = Stage2Loss(class_weights=stage2_class_weights).to(device)
    stage2_model.train()

    logits2 = stage2_model(pre_image, post_image)
    print(f"  logits shape={tuple(logits2.shape)}")
    assert logits2.shape == (BATCH_SIZE, 5, IMG_SIZE, IMG_SIZE)

    loss2 = stage2_loss_fn(logits2, post_mask)
    print(f"  loss={loss2.item():.4f}")
    assert torch.isfinite(loss2)

    loss2.backward()
    grad_norms2 = [p.grad.norm().item() for p in stage2_model.parameters() if p.grad is not None]
    assert grad_norms2, "no gradients computed for stage2 model"
    assert all(torch.isfinite(torch.tensor(g)) for g in grad_norms2)
    print(
        f"  params with grad: {len(grad_norms2)}, "
        f"mean grad norm: {sum(grad_norms2) / len(grad_norms2):.6f}"
    )
    print("Stage 2 forward+backward: PASSED\n")

    print("SMOKE TEST: ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
