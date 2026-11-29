"""Channel layout of the grid coefficients."""

from __future__ import annotations

GAIN = 0
OFFSET = 1
NUM_COEFFS = 2


def coeff_channels(output: int) -> tuple[int, int]:
    """(gain, offset) channel indices of an output channel."""
    return NUM_COEFFS * output + GAIN, NUM_COEFFS * output + OFFSET
