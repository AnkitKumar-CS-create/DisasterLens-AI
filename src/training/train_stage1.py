"""Stage 1 training run: building footprint localization.

Second run, tuned from the first short run's diagnosis (see
docs/model_architecture.md / conversation history): dampened pos_weight,
warmup+cosine LR schedule, added photometric augmentation, early stopping.
256x256, up to 12 epochs, full 2,341-tile train split, catalog/source-scene-
group val split (splits/train_val_split.csv, unmodified).

Usage:
    python src/training/train_stage1.py
"""

import json
import time
from pathlib import Path

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from data.dataset import XBDDataset
from models.unet import build_localization_model
from training.losses import Stage1Loss
from training.metrics import BinarySegMetrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASS_WEIGHTS_JSON = PROJECT_ROOT / "docs" / "class_weights.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "stage1"
RUN_DIR = PROJECT_ROOT / "runs" / "stage1_run2"
LOG_JSON = RUN_DIR / "training_log.json"

IMG_SIZE = 256
EPOCHS = 12
WARMUP_EPOCHS = 1
BATCH_SIZE = 8
PEAK_LR = 1e-4
MIN_LR = 1e-6
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
EARLY_STOP_PATIENCE = 4
SEED = 42


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    print("WARNING: MPS not available, falling back to CPU")
    return torch.device("cpu")


def run_epoch(model, loader, loss_fn, device, optimizer=None, scheduler=None) -> dict:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    metrics = BinarySegMetrics()
    total_loss = 0.0
    n_samples = 0
    peak_mem_mb = 0.0
    t0 = time.time()

    grad_ctx = torch.enable_grad() if is_train else torch.no_grad()
    with grad_ctx:
        for batch in loader:
            pre_image = batch["pre_image"].to(device)
            pre_mask = batch["pre_mask"].to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(pre_image)
            loss = loss_fn(logits, pre_mask)

            if is_train:
                loss.backward()
                optimizer.step()
                scheduler.step()

            bs = pre_image.shape[0]
            total_loss += loss.item() * bs
            n_samples += bs
            metrics.update(logits.detach(), pre_mask)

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
        weights = json.load(f)
    stage1_pos_weight = weights["stage1_pos_weight"]
    print(f"stage1_pos_weight = {stage1_pos_weight:.4f}")

    train_ds = XBDDataset(split="train", img_size=IMG_SIZE, augment=True, seed=SEED)
    val_ds = XBDDataset(split="val", img_size=IMG_SIZE, augment=False)
    print(f"train tiles: {len(train_ds)}  val tiles: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        persistent_workers=True,
    )

    model = build_localization_model().to(device)
    loss_fn = Stage1Loss(pos_weight=stage1_pos_weight).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=WEIGHT_DECAY)

    steps_per_epoch = len(train_loader)
    warmup_steps = steps_per_epoch * WARMUP_EPOCHS
    total_steps = steps_per_epoch * EPOCHS
    cosine_steps = max(1, total_steps - warmup_steps)
    warmup_sched = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=cosine_steps, eta_min=MIN_LR)
    scheduler = SequentialLR(
        optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_steps]
    )
    print(f"LR schedule: {warmup_steps} warmup steps -> {cosine_steps} cosine steps "
          f"(peak={PEAK_LR}, min={MIN_LR})")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(RUN_DIR))

    history = []
    best_val_dice = -1.0
    epochs_since_improvement = 0
    best_ckpt_path = CHECKPOINT_DIR / "best.pt"
    last_ckpt_path = CHECKPOINT_DIR / "last.pt"
    run_start = time.time()
    stopped_early_at = None

    for epoch in range(1, EPOCHS + 1):
        print(f"\n=== Epoch {epoch}/{EPOCHS} ===")
        train_metrics = run_epoch(
            model, train_loader, loss_fn, device, optimizer=optimizer, scheduler=scheduler
        )
        val_metrics = run_epoch(model, val_loader, loss_fn, device, optimizer=None)

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"train: loss={train_metrics['loss']:.4f} iou={train_metrics['iou']:.4f} "
            f"dice={train_metrics['dice_f1']:.4f} prec={train_metrics['precision']:.4f} "
            f"rec={train_metrics['recall']:.4f} lr={current_lr:.2e} "
            f"({train_metrics['samples_per_sec']:.2f} samples/sec, "
            f"{train_metrics['elapsed_sec']:.1f}s)"
        )
        print(
            f"val:   loss={val_metrics['loss']:.4f} iou={val_metrics['iou']:.4f} "
            f"dice={val_metrics['dice_f1']:.4f} prec={val_metrics['precision']:.4f} "
            f"rec={val_metrics['recall']:.4f} "
            f"({val_metrics['samples_per_sec']:.2f} samples/sec, "
            f"{val_metrics['elapsed_sec']:.1f}s)"
        )
        print(
            f"MPS driver memory (peak this epoch): "
            f"train={train_metrics['peak_mps_driver_mb']:.1f}MB "
            f"val={val_metrics['peak_mps_driver_mb']:.1f}MB"
        )

        for k, v in train_metrics.items():
            writer.add_scalar(f"train/{k}", v, epoch)
        for k, v in val_metrics.items():
            writer.add_scalar(f"val/{k}", v, epoch)
        writer.add_scalar("train/lr", current_lr, epoch)

        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics, "lr": current_lr})

        config = {
            "img_size": IMG_SIZE,
            "batch_size": BATCH_SIZE,
            "peak_lr": PEAK_LR,
            "min_lr": MIN_LR,
            "warmup_epochs": WARMUP_EPOCHS,
            "weight_decay": WEIGHT_DECAY,
            "encoder": "resnet34",
            "stage1_pos_weight": stage1_pos_weight,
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

        if val_metrics["dice_f1"] > best_val_dice:
            best_val_dice = val_metrics["dice_f1"]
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
            print(f"New best val dice_f1={best_val_dice:.4f} -> saved {best_ckpt_path}")
        else:
            epochs_since_improvement += 1
            print(f"No improvement for {epochs_since_improvement} epoch(s) "
                  f"(patience={EARLY_STOP_PATIENCE})")
            if epochs_since_improvement >= EARLY_STOP_PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                stopped_early_at = epoch
                break

    total_elapsed = time.time() - run_start
    writer.close()

    with open(LOG_JSON, "w") as f:
        json.dump(
            {
                "history": history,
                "best_val_dice_f1": best_val_dice,
                "best_checkpoint": str(best_ckpt_path),
                "last_checkpoint": str(last_ckpt_path),
                "stopped_early_at_epoch": stopped_early_at,
                "total_elapsed_sec": total_elapsed,
                "device": str(device),
                "config": {
                    "img_size": IMG_SIZE,
                    "epochs_planned": EPOCHS,
                    "warmup_epochs": WARMUP_EPOCHS,
                    "batch_size": BATCH_SIZE,
                    "peak_lr": PEAK_LR,
                    "min_lr": MIN_LR,
                    "weight_decay": WEIGHT_DECAY,
                    "num_workers": NUM_WORKERS,
                    "early_stop_patience": EARLY_STOP_PATIENCE,
                    "stage1_pos_weight": stage1_pos_weight,
                    "seed": SEED,
                },
            },
            f,
            indent=2,
        )

    print(f"\nTotal training time: {total_elapsed:.1f}s")
    print(f"Epochs run: {len(history)}/{EPOCHS}" + (" (early stopped)" if stopped_early_at else ""))
    print(f"Best val dice_f1: {best_val_dice:.4f}")
    print(f"Best checkpoint: {best_ckpt_path}")
    print(f"Last checkpoint: {last_ckpt_path}")
    print(f"Training log: {LOG_JSON}")


if __name__ == "__main__":
    main()
