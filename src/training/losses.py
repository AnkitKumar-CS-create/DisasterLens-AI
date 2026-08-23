"""Combined weighted-classification + Dice losses for both stages.

Class weights (BCE pos_weight for stage 1, CE class weights for stage 2)
are loaded from docs/class_weights.json, computed from the train split
only by src/data/compute_class_weights.py — see that file and
docs/model_architecture.md for the weighting rationale.
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class Stage1Loss(nn.Module):
    """BCE(pos_weight) + Dice for binary building localization."""

    def __init__(self, pos_weight: float, bce_weight: float = 1.0, dice_weight: float = 1.0):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor(float(pos_weight)))
        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True)
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: (B,1,H,W); target: (B,H,W) in {0,1}
        target_f = target.unsqueeze(1).float()
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, target_f, pos_weight=self.pos_weight
        )
        dice = self.dice(logits, target_f)
        return self.bce_weight * bce + self.dice_weight * dice


class Stage2Loss(nn.Module):
    """Weighted CE + multiclass Dice for 5-class damage segmentation."""

    def __init__(
        self, class_weights: list[float], ce_weight: float = 1.0, dice_weight: float = 1.0
    ):
        super().__init__()
        self.register_buffer("weight", torch.tensor(class_weights, dtype=torch.float32))
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.dice = smp.losses.DiceLoss(mode="multiclass", from_logits=True)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: (B,5,H,W); target: (B,H,W) in {0..4}
        ce = nn.functional.cross_entropy(logits, target, weight=self.weight)
        dice = self.dice(logits, target)
        return self.ce_weight * ce + self.dice_weight * dice
