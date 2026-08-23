"""Pixel-confusion-matrix-based binary segmentation metrics.

Accumulates TP/FP/FN/TN across an entire epoch (memory-cheap: four running
scalars, not per-batch lists) and computes IoU, Dice/F1, precision, recall,
and pixel accuracy once at epoch end.
"""

import torch


class BinarySegMetrics:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        # logits: (B,1,H,W) raw; target: (B,H,W) in {0,1}
        with torch.no_grad():
            probs = torch.sigmoid(logits.squeeze(1))
            preds = probs > self.threshold
            target_bool = target.bool()
            self.tp += (preds & target_bool).sum().item()
            self.fp += (preds & ~target_bool).sum().item()
            self.fn += ((~preds) & target_bool).sum().item()
            self.tn += ((~preds) & ~target_bool).sum().item()

    def compute(self) -> dict:
        eps = 1e-7
        iou = self.tp / (self.tp + self.fp + self.fn + eps)
        dice = 2 * self.tp / (2 * self.tp + self.fp + self.fn + eps)
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        pixel_acc = (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + eps)
        return {
            "iou": iou,
            "dice_f1": dice,
            "precision": precision,
            "recall": recall,
            "pixel_acc": pixel_acc,
        }
