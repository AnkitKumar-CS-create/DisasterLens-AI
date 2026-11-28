"""Sprint 7: post-hoc temperature scaling for Stage 2's damage-class
confidence, fit against the real validation split with the real trained
checkpoint - no retraining, no new model, a single scalar T fit on top of
the model's existing logits (Guo et al. 2017, "On Calibration of Modern
Neural Networks").

Only true-building pixels (post_mask > 0) are used, matching exactly how
the raw HIGH/MEDIUM/LOW bucket-accuracy table in README "Confidence &
Uncertainty" / inference/uncertainty.py was originally measured (458 val
tiles, 2,210,292 true-building pixels) - this script's own "raw" bucket
table is expected to closely reproduce those already-published numbers as
an internal consistency check, not a new measurement methodology.

T is fit by minimizing NLL (cross-entropy) of logits/T against the true
labels over the full validation set at once - the standard, simplest
temperature-scaling procedure. T > 1 flattens (softens) the softmax
distribution; T < 1 sharpens it. Writes docs/calibration_report.json,
consumed by inference/pipeline.py at startup (missing file degrades
gracefully to T=1.0 - no calibration effect, identical to pre-Sprint-7
behavior) and served read-only via GET /api/v1/calibration.

Usage:
    python src/inference/calibrate_confidence.py [--output docs/calibration_report.json]
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.dataset import XBDDataset
from inference.checkpoints import load_checkpoint
from models.siamese_unet import SiameseUNet

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGE2_CKPT = PROJECT_ROOT / "checkpoints" / "stage2" / "best.pt"
DEFAULT_OUTPUT = PROJECT_ROOT / "docs" / "calibration_report.json"

IMG_SIZE = 256
BATCH_SIZE = 8
NUM_WORKERS = 4
NUM_CLASSES = 5

# Same 4 buckets as the already-published raw-confidence table in
# README "Confidence & Uncertainty" / inference/uncertainty.py, so the
# before/after numbers in the calibration report are directly comparable.
BUCKET_EDGES = [0.20, 0.50, 0.80, 0.95, 1.0001]  # last edge > 1.0 to include prob==1.0
BUCKET_LABELS = ["0.20-0.50", "0.50-0.80", "0.80-0.95", "0.95-1.00"]

# Same binning scheme, used for Expected Calibration Error (ECE) -
# standard 10-bin ECE, the most common single-number calibration metric.
ECE_NUM_BINS = 10


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def collect_val_logits_and_labels(model, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Runs Stage 2 over the full real validation split, restricted to
    true-building pixels (post_mask > 0). Returns (logits: (N,5), labels:
    (N,)) as CPU float32/int64 tensors."""
    val_ds = XBDDataset(split="val", img_size=IMG_SIZE, augment=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    all_logits = []
    all_labels = []
    for batch in val_loader:
        pre_image = batch["pre_image"].to(device)
        post_image = batch["post_image"].to(device)
        post_mask = batch["post_mask"].to(device)

        logits = model(pre_image, post_image)  # (B,5,H,W)
        mask = post_mask > 0  # true-building pixels only

        # (B,5,H,W) -> (B,H,W,5) so boolean-masking keeps the class axis intact
        logits_bhwc = logits.permute(0, 2, 3, 1)
        all_logits.append(logits_bhwc[mask].cpu())
        all_labels.append(post_mask[mask].cpu())

    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0), len(val_ds)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Single scalar T minimizing NLL(logits/T, labels) via LBFGS on the
    full validation set at once - the standard temperature-scaling
    procedure. Parametrized as log_T so T = exp(log_T) stays positive
    throughout optimization without needing a manual clamp."""
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.05, max_iter=100)
    nll = torch.nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        loss = nll(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.exp().item())


def bucket_accuracy(max_prob: torch.Tensor, correct: torch.Tensor) -> dict:
    """max_prob, correct: (N,) tensors -> {bucket_label: {accuracy, pixel_count}}."""
    out = {}
    for lo, hi, label in zip(BUCKET_EDGES[:-1], BUCKET_EDGES[1:], BUCKET_LABELS):
        in_bucket = (max_prob >= lo) & (max_prob < hi)
        n = int(in_bucket.sum().item())
        acc = float(correct[in_bucket].float().mean().item()) if n > 0 else None
        out[label] = {"accuracy": acc, "pixel_count": n}
    return out


def expected_calibration_error(max_prob: torch.Tensor, correct: torch.Tensor, num_bins: int = ECE_NUM_BINS) -> float:
    """Standard equal-width-bin ECE: sum over bins of (bin_size/N) * |bin_accuracy - bin_mean_confidence|."""
    n = max_prob.shape[0]
    edges = torch.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    for i in range(num_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (max_prob > lo) & (max_prob <= hi) if i > 0 else (max_prob >= lo) & (max_prob <= hi)
        bin_n = int(in_bin.sum().item())
        if bin_n == 0:
            continue
        bin_acc = float(correct[in_bin].float().mean().item())
        bin_conf = float(max_prob[in_bin].mean().item())
        ece += (bin_n / n) * abs(bin_acc - bin_conf)
    return ece


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}")
    print(f"Stage 2 checkpoint: {STAGE2_CKPT}")

    if not STAGE2_CKPT.exists():
        raise RuntimeError(f"Stage 2 checkpoint not found at {STAGE2_CKPT} - cannot calibrate without it")

    ckpt, stage2_sha256 = load_checkpoint(STAGE2_CKPT)
    model = SiameseUNet(num_classes=NUM_CLASSES, encoder_weights=None)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    print(f"Loaded checkpoint epoch {ckpt['epoch']}\n")

    print("Running Stage 2 over the full real validation split...")
    t0 = time.time()
    logits, labels, n_tiles = collect_val_logits_and_labels(model, device)
    elapsed = time.time() - t0
    print(f"Collected {logits.shape[0]:,} true-building pixels from {n_tiles} val tiles in {elapsed:.1f}s\n")

    preds_raw = logits.argmax(dim=1)
    correct = (preds_raw == labels)
    probs_raw = torch.softmax(logits.double(), dim=1).float()
    max_prob_raw = probs_raw.max(dim=1).values

    print("Fitting temperature via LBFGS on the full validation set...")
    temperature = fit_temperature(logits, labels)
    print(f"Fitted temperature: {temperature:.4f}\n")

    probs_cal = torch.softmax((logits.double() / temperature), dim=1).float()
    max_prob_cal = probs_cal.max(dim=1).values
    # Argmax is invariant to dividing all logits by a positive scalar, so
    # `correct` (and thus accuracy-per-bucket for a FIXED set of pixels) is
    # identical before/after - temperature scaling recalibrates confidence
    # values, it does not change which prediction is picked.

    ece_raw = expected_calibration_error(max_prob_raw, correct)
    ece_cal = expected_calibration_error(max_prob_cal, correct)
    bucket_raw = bucket_accuracy(max_prob_raw, correct)
    bucket_cal = bucket_accuracy(max_prob_cal, correct)

    print(f"ECE raw:        {ece_raw:.4f}")
    print(f"ECE calibrated: {ece_cal:.4f}")
    print("\nBucket accuracy (raw):")
    for label, v in bucket_raw.items():
        print(f"  {label}: {v['accuracy']} ({v['pixel_count']:,} px)")
    print("\nBucket accuracy (calibrated confidence values, same pixels/correctness):")
    for label, v in bucket_cal.items():
        print(f"  {label}: {v['accuracy']} ({v['pixel_count']:,} px)")

    report = {
        "method": "temperature_scaling",
        "fitted_at": datetime.now(timezone.utc).isoformat(),
        "stage2_checkpoint": str(STAGE2_CKPT.relative_to(PROJECT_ROOT)),
        "stage2_epoch": ckpt["epoch"],
        "stage2_sha256": stage2_sha256,
        "device": str(device),
        "val_split_tiles": n_tiles,
        "val_true_building_pixels": int(logits.shape[0]),
        "temperature": round(temperature, 4),
        "ece_raw": round(ece_raw, 4),
        "ece_calibrated": round(ece_cal, 4),
        "ece_num_bins": ECE_NUM_BINS,
        "bucket_accuracy_raw": bucket_raw,
        "bucket_accuracy_calibrated": bucket_cal,
        "notes": (
            "Temperature > 1.0 means the model's raw softmax was overconfident "
            "(a common property of modern CNNs) - dividing logits by T before "
            "softmax flattens the distribution toward less extreme probabilities. "
            "ECE measures average |confidence - accuracy| across bins; lower is "
            "better calibrated. Calibration recalibrates confidence VALUES only - "
            "it does not change which class is predicted (argmax is invariant to "
            "a positive scalar divisor), so it cannot change damage_class, "
            "review_required's stage_disagreement/severe_damage rules, or "
            "priority_score's severity term."
        ),
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
