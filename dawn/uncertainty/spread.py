"""Uncertainty from the spread of flow samples."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from dawn.data.color import lab_to_linear
from dawn.flow.render import RenderSettings, render
from dawn.flow.sampler import Method, sample_parts
from dawn.flow.tokens import TokenLayout


@dataclass(frozen=True)
class SpreadResult:
    """Ensemble mean and spread maps of a batch."""

    sample_rgb: torch.Tensor
    sample_lab: torch.Tensor
    rgb: torch.Tensor
    lab: torch.Tensor
    l_std: torch.Tensor
    ab_std: torch.Tensor
    num_samples: int


def spread_from_parts(
    parts: Mapping[str, torch.Tensor],
    thermal: torch.Tensor,
    size: tuple[int, int],
    settings: RenderSettings,
) -> SpreadResult:
    """Render each sample and compute the mean image and spread maps."""
    if not parts:
        raise ValueError("parts is empty: expected the dict sample_parts returns")
    counts = {name: int(value.shape[0]) for name, value in parts.items()}
    if len(set(counts.values())) != 1:
        raise ValueError(f"parts disagree on the sample count S: {counts}")
    num_samples = next(iter(counts.values()))
    if num_samples < 1:
        raise ValueError(f"parts carry {num_samples} samples, need at least 1")

    mean: torch.Tensor | None = None
    m2: torch.Tensor | None = None
    first: torch.Tensor | None = None
    first_lab: torch.Tensor | None = None
    for index in range(num_samples):
        member = render(
            {name: value[index] for name, value in parts.items()}, thermal, size, settings
        )
        lab = member["lab"].to(torch.float32)
        if first is None:
            first, first_lab = member["rgb"], lab
            mean, m2 = torch.zeros_like(lab), torch.zeros_like(lab)
        delta = lab - mean
        mean = mean + delta / (index + 1)
        m2 = m2 + delta * (lab - mean)

    variance = m2 / (num_samples - 1) if num_samples > 1 else torch.zeros_like(m2)
    return SpreadResult(
        sample_rgb=first,
        sample_lab=first_lab,
        rgb=lab_to_linear(mean).clamp(0.0, 1.0),
        lab=mean,
        l_std=variance[:, 0:1].sqrt(),
        ab_std=(variance[:, 1:2] + variance[:, 2:3]).sqrt(),
        num_samples=num_samples,
    )


@torch.no_grad()
def sample_with_spread(
    velocity_model,
    encoded: Mapping[str, torch.Tensor],
    layout: TokenLayout,
    mean: torch.Tensor,
    std: torch.Tensor,
    thermal: torch.Tensor,
    size: tuple[int, int],
    settings: RenderSettings,
    *,
    num_samples: int = 8,
    method: Method = "euler",
    nfe: int = 2,
    generator: torch.Generator | None = None,
    image_ids: Sequence[str] | None = None,
) -> SpreadResult:
    """Draw several samples and compute their mean and spread."""
    parts = sample_parts(
        velocity_model,
        encoded["patch_tokens"],
        layout,
        mean,
        std,
        attn_bias=encoded.get("attn_bias"),
        thumb=encoded.get("thumb"),
        method=method,
        nfe=nfe,
        num_samples=num_samples,
        generator=generator,
        image_ids=image_ids,
    )
    return spread_from_parts(parts, thermal, size, settings)
