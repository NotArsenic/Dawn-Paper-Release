"""Token standardisation and running moments."""

from __future__ import annotations

import torch

STD_FLOOR = 1e-6


def _check(tokens: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> None:
    """Raise if the statistics do not match the tokens."""
    if mean.ndim != 1 or std.ndim != 1 or mean.shape != std.shape:
        raise ValueError(
            f"stats must be matching (D,) vectors, got {tuple(mean.shape)}, " f"{tuple(std.shape)}"
        )
    if tokens.shape[-1] != mean.shape[0]:
        raise ValueError(
            f"tokens have {tokens.shape[-1]} values per token but the stats have {mean.shape[0]}: "
            "the token layout and the stats disagree"
        )


def standardize(tokens: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Standardise tokens with per-channel mean and std."""
    _check(tokens, mean, std)
    mean, std = mean.to(tokens), std.to(tokens)
    return (tokens - mean) / std.clamp(min=STD_FLOOR)


def unstandardize(tokens: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Undo standardize."""
    _check(tokens, mean, std)
    mean, std = mean.to(tokens), std.to(tokens)
    return tokens * std.clamp(min=STD_FLOOR) + mean


class WeightedMoments:
    """Running weighted mean and variance per channel."""

    def __init__(self, dim: int):
        """Start with empty sums."""
        self.total = torch.zeros((), dtype=torch.float64)
        self.sum = torch.zeros(dim, dtype=torch.float64)
        self.sum_sq = torch.zeros(dim, dtype=torch.float64)

    @torch.no_grad()
    def add(self, values: torch.Tensor, weights: torch.Tensor | None) -> None:
        """Add a batch of values with optional weights."""
        values = values.detach().cpu().to(torch.float64)
        w = (
            torch.ones(values.shape[0], dtype=torch.float64)
            if weights is None
            else (weights.detach().cpu().to(torch.float64))
        )
        self.total += w.sum()
        self.sum += (values * w[:, None]).sum(dim=0)
        self.sum_sq += (values.pow(2) * w[:, None]).sum(dim=0)

    def finalize(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean and std vectors as float32."""
        if float(self.total) <= 0:
            raise ValueError("no weight was added, so there are no statistics")
        mean = self.sum / self.total
        var = (self.sum_sq / self.total - mean.pow(2)).clamp(min=0.0)
        if float(self.total) > 1.0:
            var = var * (self.total / (self.total - 1.0))
        return mean.to(torch.float32), var.sqrt().clamp(min=STD_FLOOR).to(torch.float32)
