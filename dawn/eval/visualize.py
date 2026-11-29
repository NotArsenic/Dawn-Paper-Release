"""Comparison grids for qualitative evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch

from dawn.data.color import linear_to_srgb

L_SCALE = 10.0
AB_SCALE = 10.0


def colorize(value: torch.Tensor, vmax: float, cmap: str = "magma") -> torch.Tensor:
    """Map a single-channel image to sRGB with a colormap."""
    if value.ndim != 4 or value.shape[1] != 1:
        raise ValueError(f"colorize needs a (B, 1, H, W) map, got {tuple(value.shape)}")
    if vmax <= 0:
        raise ValueError(f"vmax must be positive, got {vmax}")
    from matplotlib import colormaps

    normalized = (value.detach().float().clamp(min=0.0) / vmax).clamp(0.0, 1.0)
    table = torch.as_tensor(
        colormaps[cmap](torch.linspace(0, 1, 256).numpy())[:, :3], dtype=torch.float32
    )
    idx = (normalized[:, 0] * 255).round().long().clamp(0, 255)
    return table.to(value.device)[idx].permute(0, 3, 1, 2).contiguous()


def grey_to_rgb(thermal: torch.Tensor) -> torch.Tensor:
    """Repeat a single-channel image into three channels."""
    if thermal.ndim != 4 or thermal.shape[1] != 1:
        raise ValueError(f"expected (B, 1, H, W) thermal, got {tuple(thermal.shape)}")
    return thermal.detach().float().clamp(0.0, 1.0).expand(-1, 3, -1, -1)


def make_comparison_grid(
    thermal: torch.Tensor,
    generated: torch.Tensor,
    real: torch.Tensor,
    l_std: torch.Tensor | None = None,
    ab_std: torch.Tensor | None = None,
    pad: int = 2,
    l_scale: float = L_SCALE,
    ab_scale: float = AB_SCALE,
) -> torch.Tensor:
    """Side-by-side grid of thermal input, output and photograph."""
    panels = [grey_to_rgb(thermal), _srgb(generated), _srgb(real)]
    if l_std is not None:
        panels.append(colorize(l_std, l_scale))
    if ab_std is not None:
        panels.append(colorize(ab_std, ab_scale))

    shapes = {(p.shape[0], *p.shape[-2:]) for p in panels}
    if len(shapes) != 1:
        raise ValueError(f"panels disagree on (N, H, W): {sorted(shapes)}")
    n, h, w = panels[0].shape[0], *panels[0].shape[-2:]
    cols = len(panels)
    out = torch.ones(3, n * (h + pad) - pad, cols * (w + pad) - pad)
    for r in range(n):
        for c, panel in enumerate(panels):
            y, x = r * (h + pad), c * (w + pad)
            out[:, y : y + h, x : x + w] = panel[r].cpu()
    return out


def _srgb(linear: torch.Tensor) -> torch.Tensor:
    """Clamp linear RGB and convert it to sRGB."""
    if linear.ndim != 4 or linear.shape[1] != 3:
        raise ValueError(f"expected (N, 3, H, W) linear RGB, got {tuple(linear.shape)}")
    return linear_to_srgb(linear.detach().float().clamp(0.0, 1.0))


def save_grid(grid: torch.Tensor, path: str | Path) -> Path:
    """Save an sRGB grid as PNG through a temporary file."""
    import os

    import numpy as np
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = (grid.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    partial = path.with_name(f"{path.stem}.partial.png")
    Image.fromarray(array).save(partial, format="PNG")
    os.replace(partial, path)
    return path


def save_comparison_sheets(
    output_dir: str | Path,
    thermal: torch.Tensor,
    generated: torch.Tensor,
    real: torch.Tensor,
    l_std: torch.Tensor | None = None,
    ab_std: torch.Tensor | None = None,
    image_ids: Sequence[str] | None = None,
    rows_per_sheet: int = 4,
    prefix: str = "examples",
    **grid_kwargs,
) -> list[Path]:
    """Save comparison batches as multi-row PNG sheets."""
    output_dir = Path(output_dir)
    total = thermal.shape[0]
    paths: list[Path] = []
    for sheet, start in enumerate(range(0, total, rows_per_sheet)):
        sl = slice(start, min(start + rows_per_sheet, total))
        grid = make_comparison_grid(
            thermal[sl],
            generated[sl],
            real[sl],
            None if l_std is None else l_std[sl],
            None if ab_std is None else ab_std[sl],
            **grid_kwargs,
        )
        paths.append(save_grid(grid, output_dir / f"{prefix}_{sheet:03d}.png"))
        if image_ids is not None:
            (output_dir / f"{prefix}_{sheet:03d}.txt").write_text(
                "\n".join(image_ids[sl]) + "\n", encoding="utf-8"
            )
    return paths
