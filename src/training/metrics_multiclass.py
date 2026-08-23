"""Confusion-matrix-based multiclass segmentation metrics.

Accumulates a (num_classes x num_classes) pixel confusion matrix across an
epoch, then derives per-class IoU/F1, macro F1, mean IoU, and pixel accuracy
at epoch end.
"""

import torch

DAMAGE_CLASS_NAMES = ["background", "no-damage", "minor-damage", "major-damage", "destroyed"]


class MulticlassSegMetrics:
    def __init__(self, num_classes: int = 5):
        self.num_classes = num_classes
        self.confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        # logits: (B,C,H,W); target: (B,H,W) in {0..C-1}
        with torch.no_grad():
            preds = logits.argmax(dim=1).reshape(-1).cpu()
            target_flat = target.reshape(-1).cpu()
            idx = target_flat * self.num_classes + preds
            cm = torch.bincount(idx, minlength=self.num_classes**2)
            self.confusion += cm.reshape(self.num_classes, self.num_classes)

    def compute(self) -> dict:
        cm = self.confusion.float()
        tp = cm.diag()
        fp = cm.sum(dim=0) - tp
        fn = cm.sum(dim=1) - tp
        eps = 1e-7

        iou_per_class = tp / (tp + fp + fn + eps)
        f1_per_class = 2 * tp / (2 * tp + fp + fn + eps)
        pixel_acc = (tp.sum() / cm.sum().clamp(min=eps)).item()

        return {
            "mean_iou": iou_per_class.mean().item(),
            "macro_f1": f1_per_class.mean().item(),
            "pixel_acc": pixel_acc,
            "iou_per_class": {
                DAMAGE_CLASS_NAMES[i]: iou_per_class[i].item() for i in range(self.num_classes)
            },
            "f1_per_class": {
                DAMAGE_CLASS_NAMES[i]: f1_per_class[i].item() for i in range(self.num_classes)
            },
            "confusion_matrix": self.confusion.tolist(),
        }
