"""Small CNN encoder for the no-DINOv3 ablation."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from dawn.data.resample import area_downsample
from dawn.models.encoder import EncoderOutput

STAGES = 4


def _block(c_in: int, c_out: int, stride: int) -> nn.Sequential:
    """Conv, GroupNorm and GELU."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1),
        nn.GroupNorm(8, c_out),
        nn.GELU(),
    )


class CNNEncoder(nn.Module):
    """Thermal frame to (B, N, embed_dim) patch tokens with a small CNN trained from scratch."""

    patch_size = 2**STAGES

    def __init__(self, input_size=(512, 640), embed_dim: int = 384, widths=(48, 96, 192)):
        """Build the convolutional stages and the token projection."""
        super().__init__()
        self.input_size = (int(input_size[0]), int(input_size[1]))
        if self.input_size[0] % self.patch_size or self.input_size[1] % self.patch_size:
            raise ValueError(f"input {self.input_size} is not divisible by {self.patch_size}")
        self.embed_dim = int(embed_dim)
        chans = [1, *widths, self.embed_dim]
        self.stem = nn.Sequential(*[_block(chans[i], chans[i + 1], 2) for i in range(STAGES)])
        self.context = _block(self.embed_dim, self.embed_dim, 1)
        self.proj = nn.Conv2d(self.embed_dim, self.embed_dim, 1)
        self.norm = nn.LayerNorm(self.embed_dim)

    @classmethod
    def from_config(cls, cfg: Mapping) -> CNNEncoder:
        """Build the encoder from the encoder config section."""
        if int(cfg.get("patch_size", 16)) != cls.patch_size:
            raise ValueError(f"the CNN encoder has a fixed patch size of {cls.patch_size}")
        return cls(input_size=tuple(cfg["input_size"]), embed_dim=int(cfg.get("cnn_dim", 384)))

    @property
    def patch_grid(self) -> tuple[int, int]:
        """(rows, cols) of the token grid."""
        return self.input_size[0] // self.patch_size, self.input_size[1] // self.patch_size

    def num_params(self) -> int:
        """Number of parameters."""
        return sum(p.numel() for p in self.parameters())

    def forward(self, thermal: torch.Tensor, return_attn: bool = True) -> EncoderOutput:
        """Patch tokens of a thermal frame; there is no attention map."""
        if tuple(thermal.shape[-2:]) != self.input_size:
            raise ValueError(f"thermal is {tuple(thermal.shape[-2:])}, expected {self.input_size}")
        x = self.stem(thermal.to(self.proj.weight.dtype) - 0.5)
        x = self.proj(x + self.context(x))
        tokens = self.norm(x.flatten(2).transpose(1, 2))
        return EncoderOutput(tokens, tokens.mean(dim=1), None)

    def forward_frozen(self, rgb: torch.Tensor) -> EncoderOutput:
        """Zeros of the token shape; there is no frozen counterpart, so L_align must be off."""
        gy, gx = self.patch_grid
        zeros = rgb.new_zeros(rgb.shape[0], gy * gx, self.embed_dim)
        return EncoderOutput(zeros, zeros[:, 0], None)

    def encode(self, thermal: torch.Tensor, return_attn: bool = True) -> dict[str, torch.Tensor]:
        """Conditioning as DINOEncoder.encode returns it, without attn_bias."""
        out = self.forward(thermal)
        gy, gx = self.patch_grid
        batch, _, channels = out.patch_tokens.shape
        return {
            "patch_tokens": out.patch_tokens,
            "patch_map": out.patch_tokens.transpose(1, 2).reshape(batch, channels, gy, gx),
            "cls": out.cls_token,
            "thumb": self.thumbnail(thermal),
        }

    def thumbnail(self, thermal: torch.Tensor) -> torch.Tensor:
        """Thermal frame area-downsampled to the token grid."""
        thermal = thermal.to(torch.float32).clamp(0.0, 1.0)
        with torch.autocast(device_type=thermal.device.type, enabled=False):
            return area_downsample(thermal, self.patch_grid)
