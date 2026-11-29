"""Checkpoint loading for inference."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from dawn.flow.render import RenderSettings
from dawn.flow.tokens import TokenLayout
from dawn.flow.trainer import build_models
from dawn.models.refiner import LocalRefiner


@dataclass(frozen=True)
class InferenceBundle:
    """Models, layout, statistics and render settings loaded from a checkpoint."""

    encoder: nn.Module
    velocity: nn.Module
    layout: TokenLayout
    mean: torch.Tensor
    std: torch.Tensor
    settings: RenderSettings
    input_size: tuple[int, int]
    render_size: tuple[int, int]
    step: int
    config: dict
    ema: bool


def _apply_ema(state: Mapping, modules: Mapping[str, nn.Module]) -> int:
    """Copy the EMA weights into the modules."""
    shadow = state["ema"]["shadow"]
    applied = 0
    with torch.no_grad():
        for prefix, module in modules.items():
            for name, param in module.named_parameters():
                key = f"{prefix}.{name}"
                if key in shadow:
                    param.copy_(shadow[key].to(param.dtype).to(param.device))
                    applied += 1
    return applied


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
    *,
    use_ema: bool = True,
) -> InferenceBundle:
    """Load a generator checkpoint with its layout and statistics."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no checkpoint at {path}")
    state = torch.load(path, map_location=device, weights_only=False)
    missing = {"config", "layout", "stats", "velocity", "lora"} - set(state)
    if missing:
        raise ValueError(
            f"{path} is not a Dawn flow checkpoint: it has no {sorted(missing)} "
            "(expected one written by FlowTrainer.save_checkpoint)"
        )

    cfg = state["config"]
    layout = TokenLayout.from_descriptor(state["layout"])
    device = torch.device(device)
    encoder, velocity, _color_head = build_models(cfg, layout, device)

    velocity.load_state_dict(state["velocity"])
    unexpected = encoder.load_state_dict(state["lora"], strict=False)[1]
    if unexpected:
        raise ValueError(f"checkpoint has unknown encoder keys: {unexpected[:4]}")

    modules = {"encoder": encoder, "velocity": velocity}
    if use_ema:
        if "ema" not in state or not state["ema"].get("shadow"):
            raise ValueError(f"{path} carries no EMA shadow; pass use_ema=False to use it anyway")
        if _apply_ema(state, modules) == 0:
            raise ValueError(
                f"{path}'s EMA shadow matched none of the encoder or velocity parameters"
            )

    for module in modules.values():
        module.eval().requires_grad_(False)

    mean, std = layout.stats_vector(state["stats"])
    return InferenceBundle(
        encoder=encoder,
        velocity=velocity,
        layout=layout,
        mean=mean.to(device),
        std=std.to(device),
        settings=RenderSettings.from_config(cfg),
        input_size=tuple(int(v) for v in state["input_size"]),
        render_size=tuple(int(v) for v in state["render_size"]),
        step=int(state.get("step", 0)),
        config=cfg,
        ema=use_ema,
    )


def load_refiner(
    path: str | Path,
    device: torch.device | str = "cpu",
    *,
    use_ema: bool = True,
) -> LocalRefiner:
    """Load a trained LocalRefiner checkpoint."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no checkpoint at {path}")
    state = torch.load(path, map_location=device, weights_only=False)
    missing = {"config", "refiner", "refiner_config"} - set(state)
    if missing:
        raise ValueError(
            f"{path} is not a Dawn refiner checkpoint: it has no {sorted(missing)} "
            "(expected one written by scripts/train_refiner.py)"
        )

    device = torch.device(device)
    refiner = LocalRefiner.from_config(state["refiner_config"]).to(device)
    refiner.load_state_dict(state["refiner"])

    if use_ema:
        if "ema" not in state or not state["ema"].get("shadow"):
            raise ValueError(f"{path} carries no EMA shadow; pass use_ema=False to use it anyway")
        if _apply_ema(state, {"refiner": refiner}) == 0:
            raise ValueError(f"{path}'s EMA shadow matched none of the refiner's parameters")

    return refiner.eval().requires_grad_(False)
