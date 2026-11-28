"""Stage 2 training run 2: dice_weight increased 1.0 -> 2.0 (ce_weight
unchanged at 1.0) to test whether stronger Dice weighting improves
minor/major-damage learning, per the run-1 diagnosis (background+no-damage
still dominate ~84% of the weighted CE loss mass despite dampened class
weights; Dice is verified class-uniform, so upweighting it directly
counters that). Everything else (dataset, split, resolution, batch size,
architecture, encoder init, class weights, augmentation, optimizer, LR,
seed, device) is unchanged from run 1. Epochs 3 -> 8 with early stopping
(patience=4) since run 1 was still improving each epoch.

Encoder is initialized from the Stage 1 best checkpoint (checkpoints/stage1/
best.pt) rather than plain ImageNet weights, since Stage 1 already learned
to localize buildings in pre-disaster imagery - a directly related task.

Usage:
    python src/training/train_stage2.py
"""

import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from data.dataset import XBDDataset
from models.siamese_unet import SiameseUNet
from training.losses import Stage2Loss
from training.metrics_multiclass import DAMAGE_CLASS_NAMES, MulticlassSegMetrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASS_WEIGHTS_JSON = PROJECT_ROOT / "docs" / "class_weights.json"
STAGE1_CKPT = PROJECT_ROOT / "checkpoints" / "stage1" / "best.pt"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "stage2"
RUN_DIR = PROJECT_ROOT / "runs" / "stage2_run2"
LOG_JSON = RUN_DIR / "training_log.json"

IMG_SIZE = 256
EPOCHS = 8
BATCH_SIZE = 8
LR = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
NUM_CLASSES = 5
SEED = 42
CE_WEIGHT = 1.0
DICE_WEIGHT = 2.0  # was 1.0 in run 1
EARLY_STOP_PATIENCE = 4


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    print("WARNING: MPS not available, falling back to CPU")
    return torch.device("cpu")


def preflight_checks(train_ds, val_ds, class_weights_json, device):
    print("=== Pre-flight checks ===")

    sample = train_ds[0]
    assert sample["pre_image"].shape == sample["post_image"].shape
    print(
        f"[1] pre/post pairing OK: {sample['disaster']}_{sample['tile_id']} "
        f"pre={tuple(sample['pre_image'].shape)} post={tuple(sample['post_image'].shape)}"
    )

    seen = set()
    step = max(1, len(train_ds) // 50)
    for i in range(0, len(train_ds), step):
        seen |= set(torch.unique(train_ds[i]["post_mask"]).tolist())
    assert seen <= {0, 1, 2, 3, 4}, f"unexpected post_mask values: {seen}"
    print(f"[2] post_mask values subset of {{0..4}} (50-sample scan): observed {sorted(seen)}")

    assert "train split only" in class_weights_json["computed_from"]
    print(f"[3] class weights computed_from = {class_weights_json['computed_from']!r}")

    weights = list(class_weights_json["stage2_class_weights"].values())
    assert len(weights) == NUM_CLASSES and min(weights) > 0
    print(f"[4] Stage2Loss = weighted CE(weights={[round(w, 3) for w in weights]}) + multiclass Dice")

    probe_model = SiameseUNet(num_classes=NUM_CLASSES, encoder_weights=None).to(device)
    with torch.no_grad():
        pre = sample["pre_image"].unsqueeze(0).to(device)
        post = sample["post_image"].unsqueeze(0).to(device)
        out = probe_model(pre, post)
    expected_shape = (1, NUM_CLASSES, IMG_SIZE, IMG_SIZE)
    assert tuple(out.shape) == expected_shape, f"got {tuple(out.shape)}, expected {expected_shape}"
    print(f"[5] model output shape OK: {tuple(out.shape)}")
    del probe_model

    print("[6] checkpointing/val-metrics correctness verified by this run completing below.")
    print("All pre-flight checks passed.\n")


def run_epoch(model, loader, loss_fn, device, optimizer=None) -> dict:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    metrics = MulticlassSegMetrics(num_classes=NUM_CLASSES)
    total_loss = 0.0
    n_samples = 0
    peak_mem_mb = 0.0
    t0 = time.time()

    grad_ctx = torch.enable_grad() if is_train else torch.no_grad()
    with grad_ctx:
        for batch in loader:
            pre_image = batch["pre_image"].to(device)
            post_image = batch["post_image"].to(device)
            post_mask = batch["post_mask"].to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(pre_image, post_image)
            loss = loss_fn(logits, post_mask)

            if is_train:
                loss.backward()
                optimizer.step()

            bs = pre_image.shape[0]
            total_loss += loss.item() * bs
            n_samples += bs
            metrics.update(logits.detach(), post_mask)

            if device.type == "mps":
                peak_mem_mb = max(peak_mem_mb, torch.mps.driver_allocated_memory() / 1e6)

    elapsed = time.time() - t0
    result = metrics.compute()
    result.update(
        {
            "loss": total_loss / n_samples,
            "n_samples": n_samples,
            "elapsed_sec": elapsed,
            "samples_per_sec": n_samples / elapsed if elapsed > 0 else 0.0,
            "peak_mps_driver_mb": peak_mem_mb,
        }
    )
    return result


def main():
    torch.manual_seed(SEED)
    device = get_device()
    print(f"Using device: {device}")

    with open(CLASS_WEIGHTS_JSON) as f:
        class_weights_json = json.load(f)
    stage2_class_weights = list(class_weights_json["stage2_class_weights"].values())

    train_ds = XBDDataset(split="train", img_size=IMG_SIZE, augment=True, seed=SEED)
    val_ds = XBDDataset(split="val", img_size=IMG_SIZE, augment=False)
    print(f"train tiles: {len(train_ds)}  val tiles: {len(val_ds)}\n")

    preflight_checks(train_ds, val_ds, class_weights_json, device)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        persistent_workers=True,
    )

    model = SiameseUNet(num_classes=NUM_CLASSES, encoder_weights=None).to(device)
    if not STAGE1_CKPT.exists():
        raise RuntimeError(f"Stage 1 checkpoint not found at {STAGE1_CKPT}")
    stage1_ckpt = torch.load(STAGE1_CKPT, map_location="cpu", weights_only=True)
    encoder_sd = {
        k[len("encoder."):]: v
        for k, v in stage1_ckpt["model_state_dict"].items()
        if k.startswith("encoder.")
    }
    model.encoder.load_state_dict(encoder_sd, strict=True)
    print(
        f"Initialized encoder from {STAGE1_CKPT} "
        f"(stage1 epoch {stage1_ckpt['epoch']}, val_dice={stage1_ckpt['val_metrics']['dice_f1']:.4f})\n"
    )

    loss_fn = Stage2Loss(
        class_weights=stage2_class_weights, ce_weight=CE_WEIGHT, dice_weight=DICE_WEIGHT
    ).to(device)
    print(f"Stage2Loss: ce_weight={CE_WEIGHT}, dice_weight={DICE_WEIGHT}\n")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(RUN_DIR))

    history = []
    best_val_macro_f1 = -1.0
    epochs_since_improvement = 0
    stopped_early_at = None
    best_ckpt_path = CHECKPOINT_DIR / "best.pt"
    last_ckpt_path = CHECKPOINT_DIR / "last.pt"
    run_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        print(f"=== Epoch {epoch}/{EPOCHS} ===")
        train_metrics = run_epoch(model, train_loader, loss_fn, device, optimizer=optimizer)
        val_metrics = run_epoch(model, val_loader, loss_fn, device, optimizer=None)

        print(
            f"train: loss={train_metrics['loss']:.4f} mean_iou={train_metrics['mean_iou']:.4f} "
            f"macro_f1={train_metrics['macro_f1']:.4f} pixel_acc={train_metrics['pixel_acc']:.4f} "
            f"({train_metrics['samples_per_sec']:.2f} samples/sec, {train_metrics['elapsed_sec']:.1f}s)"
        )
        print(
            f"val:   loss={val_metrics['loss']:.4f} mean_iou={val_metrics['mean_iou']:.4f} "
            f"macro_f1={val_metrics['macro_f1']:.4f} pixel_acc={val_metrics['pixel_acc']:.4f} "
            f"({val_metrics['samples_per_sec']:.2f} samples/sec, {val_metrics['elapsed_sec']:.1f}s)"
        )
        print("val per-class F1:", {k: round(v, 4) for k, v in val_metrics["f1_per_class"].items()})
        print("val confusion matrix (rows=true, cols=pred):")
        for name, row in zip(DAMAGE_CLASS_NAMES, val_metrics["confusion_matrix"]):
            print(f"  {name:15s} {row}")
        print(
            f"MPS driver memory (peak this epoch): "
            f"train={train_metrics['peak_mps_driver_mb']:.1f}MB val={val_metrics['peak_mps_driver_mb']:.1f}MB"
        )

        for k in ("loss", "mean_iou", "macro_f1", "pixel_acc"):
            writer.add_scalar(f"train/{k}", train_metrics[k], epoch)
            writer.add_scalar(f"val/{k}", val_metrics[k], epoch)
        for cls_name, f1 in val_metrics["f1_per_class"].items():
            writer.add_scalar(f"val/f1_{cls_name}", f1, epoch)

        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})

        config = {
            "img_size": IMG_SIZE,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "encoder": "resnet34",
            "encoder_init": str(STAGE1_CKPT),
            "stage2_class_weights": stage2_class_weights,
            "ce_weight": CE_WEIGHT,
            "dice_weight": DICE_WEIGHT,
            "early_stop_patience": EARLY_STOP_PATIENCE,
            "seed": SEED,
        }
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "train_metrics": train_metrics,
                "config": config,
            },
            last_ckpt_path,
        )

        if val_metrics["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = val_metrics["macro_f1"]
            epochs_since_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "train_metrics": train_metrics,
                    "config": config,
                },
                best_ckpt_path,
            )
            print(f"New best val macro_f1={best_val_macro_f1:.4f} -> saved {best_ckpt_path}")
        else:
            epochs_since_improvement += 1
            print(f"No improvement for {epochs_since_improvement} epoch(s) "
                  f"(patience={EARLY_STOP_PATIENCE})")
            if epochs_since_improvement >= EARLY_STOP_PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                stopped_early_at = epoch
                print()
                break
        print()

    total_elapsed = time.time() - run_start
    writer.close()

    with open(LOG_JSON, "w") as f:
        json.dump(
            {
                "history": history,
                "best_val_macro_f1": best_val_macro_f1,
                "best_checkpoint": str(best_ckpt_path),
                "last_checkpoint": str(last_ckpt_path),
                "stopped_early_at_epoch": stopped_early_at,
                "total_elapsed_sec": total_elapsed,
                "device": str(device),
                "config": {
                    "img_size": IMG_SIZE,
                    "epochs_planned": EPOCHS,
                    "batch_size": BATCH_SIZE,
                    "lr": LR,
                    "weight_decay": WEIGHT_DECAY,
                    "num_workers": NUM_WORKERS,
                    "ce_weight": CE_WEIGHT,
                    "dice_weight": DICE_WEIGHT,
                    "early_stop_patience": EARLY_STOP_PATIENCE,
                    "seed": SEED,
                    "encoder_init": str(STAGE1_CKPT),
                },
            },
            f,
            indent=2,
        )

    print(f"Total training time: {total_elapsed:.1f}s")
    print(f"Epochs run: {len(history)}/{EPOCHS}" + (" (early stopped)" if stopped_early_at else ""))
    print(f"Best val macro_f1: {best_val_macro_f1:.4f}")
    print(f"Best checkpoint: {best_ckpt_path}")
    print(f"Last checkpoint: {last_ckpt_path}")
    print(f"Training log: {LOG_JSON}")


if __name__ == "__main__":
    main()
