"""Multi-task training loss functions for DBEMNet (Section 2.3, Equations 11-12).

Combines:
  - `L_mask`:     0.5 * BCEWithLogits + soft Dice loss on parcel interior mask logits
  - `L_boundary`: 2-class negative log-likelihood loss on boundary log-probabilities
  - `L_dist`:     Mean squared error (MSE) loss on normalized signed Euclidean distance map
with equal task weights `lambda_1 = lambda_2 = lambda_3 = 1.0` by default.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    """Hybrid binary cross-entropy + per-sample soft Dice loss (`0.5 * BCE + Dice`)."""

    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target)
        probs = torch.sigmoid(logits)
        bsz = target.size(0)
        probs_flat = probs.view(bsz, -1)
        target_flat = target.view(bsz, -1)
        inter = (probs_flat * target_flat).sum(1)
        dice = (2.0 * inter + self.smooth) / (probs_flat.sum(1) + target_flat.sum(1) + self.smooth)
        return 0.5 * bce + (1.0 - dice.sum() / bsz)


class LossMulti(nn.Module):
    """2-class negative log-likelihood (with optional Jaccard term) for boundary log-probabilities."""

    def __init__(
        self,
        jaccard_weight: float = 0.0,
        class_weights: np.ndarray | None = None,
        num_classes: int = 2,
    ):
        super().__init__()
        nll_weight = (
            torch.from_numpy(class_weights.astype(np.float32))
            if class_weights is not None
            else None
        )
        self.nll_loss = nn.NLLLoss(weight=nll_weight)
        self.jaccard_weight = jaccard_weight
        self.num_classes = num_classes

    def forward(self, log_probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.ndim == 4 and targets.size(1) == 1:
            targets = targets.squeeze(1)
        loss = (1.0 - self.jaccard_weight) * self.nll_loss(log_probs, targets)
        if self.jaccard_weight > 0.0:
            eps = 1e-7
            for cls in range(self.num_classes):
                j_tgt = (targets == cls).float()
                j_out = log_probs[:, cls].exp()
                inter = (j_out * j_tgt).sum()
                union = j_out.sum() + j_tgt.sum()
                loss = loss - torch.log((inter + eps) / (union - inter + eps)) * self.jaccard_weight
        return loss


class DBEMNetMultiTaskLoss(nn.Module):
    """Joint multi-task objective `L = w1 * L_mask + w2 * L_boundary + w3 * L_dist`."""

    def __init__(self, weights: Sequence[float] = (1.0, 1.0, 1.0)):
        super().__init__()
        if len(weights) != 3:
            raise ValueError(f"Expected 3 task weights [mask, boundary, distance], got {weights}")
        self.weights = tuple(float(w) for w in weights)
        self.mask_loss = BCEDiceLoss()
        self.boundary_loss = LossMulti(num_classes=2)
        self.distance_loss = nn.MSELoss()

    def forward(
        self,
        mask_logits: torch.Tensor,
        boundary_log_probs: torch.Tensor,
        distance_pred: torch.Tensor,
        target_mask: torch.Tensor,
        target_boundary: torch.Tensor,
        target_distance: torch.Tensor,
    ) -> torch.Tensor:
        return (
            self.weights[0] * self.mask_loss(mask_logits, target_mask)
            + self.weights[1] * self.boundary_loss(boundary_log_probs, target_boundary)
            + self.weights[2] * self.distance_loss(distance_pred, target_distance)
        )


# Backward-compatible alias
LossF = DBEMNetMultiTaskLoss
