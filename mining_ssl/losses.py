from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class NTXentLoss(nn.Module):
    def __init__(self, temperature: float = 0.5) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        if z1.shape != z2.shape:
            raise ValueError("Both augmented batches must have the same shape.")

        batch_size = z1.shape[0]
        if batch_size < 1:
            raise ValueError("NT-Xent requires a non-empty batch.")

        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        embeddings = torch.cat([z1, z2], dim=0)

        logits = embeddings @ embeddings.T
        logits = logits / self.temperature
        logits.fill_diagonal_(float("-inf"))

        positive_indices = torch.arange(batch_size, device=z1.device)
        labels = torch.cat([positive_indices + batch_size, positive_indices], dim=0)
        return F.cross_entropy(logits, labels)
