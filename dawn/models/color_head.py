"""Per-patch colour classification head."""

from __future__ import annotations

import torch
import torch.nn as nn

from dawn.flow.color_bins import NUM_BINS


class ColorHead(nn.Module):
    """Linear classifier of colour-bin distributions from patch tokens."""

    def __init__(self, dino_dim: int = 384, num_bins: int = NUM_BINS):
        """LayerNorm followed by a linear projection to the bins."""
        super().__init__()
        self.norm = nn.LayerNorm(dino_dim)
        self.proj = nn.Linear(dino_dim, num_bins)

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Bin logits of each patch token."""
        return self.proj(self.norm(patch_tokens))
