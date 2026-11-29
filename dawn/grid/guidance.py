"""Thermal guidance map for slicing the brightness grid."""

from __future__ import annotations

import torch
import torch.nn.functional as F

GUIDANCE_BLUR_SIZE = 5


def compute_guidance(
    thermal: torch.Tensor,
    blur_kernel_size: int = GUIDANCE_BLUR_SIZE,
) -> torch.Tensor:
    """Guidance map: the thermal image after a replicate-padded box blur."""
    if thermal.ndim != 4 or thermal.shape[1] != 1:
        raise ValueError(f"thermal must be (B, 1, H, W), got {tuple(thermal.shape)}")
    if blur_kernel_size > 1:
        pad = blur_kernel_size // 2
        thermal = F.pad(thermal, (pad, pad, pad, pad), mode="replicate")
        thermal = F.avg_pool2d(thermal, kernel_size=blur_kernel_size, stride=1)
    return thermal.clamp(0.0, 1.0)
