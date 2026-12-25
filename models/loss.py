"""Batch construction and the shared binary cross-entropy / soft F1 objective."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F


def kong_bce_softf1_loss(
    logits: Tensor, targets: Tensor, alpha: float = 0.5, eps: float = 1e-7
) -> Tensor:
    """Kong et al. (2026) SI Table S1 composite loss: (1 - alpha) * BCE + alpha * Macro Soft-F1."""
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    tp = (probs * targets).sum(dim=0)
    fp = (probs * (1.0 - targets)).sum(dim=0)
    fn = ((1.0 - probs) * targets).sum(dim=0)
    soft_f1 = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    return (1.0 - alpha) * bce + alpha * (1.0 - soft_f1.mean())


def make_non_singleton_batches(perm: np.ndarray, batch_size: int) -> list[np.ndarray]:
    """Partition ``perm`` into batches of size <= batch_size with zero dropped samples and min size >= 2."""
    n = len(perm)
    if n < 2:
        raise ValueError(f"Need at least 2 samples for BatchNorm, got {n}")
    if n <= batch_size:
        return [perm]
    rem = n % batch_size
    batches: list[np.ndarray] = []
    if rem == 1:
        cutoff = n - (batch_size + 1)
        for i in range(0, cutoff, batch_size):
            batches.append(perm[i : i + batch_size])
        batches.append(perm[cutoff : cutoff + (batch_size - 1)])
        batches.append(perm[cutoff + (batch_size - 1) :])
    else:
        for i in range(0, n, batch_size):
            batches.append(perm[i : i + batch_size])
    return batches
