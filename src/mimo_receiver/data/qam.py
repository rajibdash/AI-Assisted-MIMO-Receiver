"""Square-QAM mapping helpers using natural-binary axis labels."""

import math

import numpy as np


def _qam_dimensions(order: int) -> tuple[int, int, int]:
    if order < 4 or order & (order - 1):
        raise ValueError("QAM order must be a power of two greater than or equal to 4")
    bits_per_symbol = int(math.log2(order))
    side = math.isqrt(order)
    if side * side != order or bits_per_symbol % 2:
        raise ValueError("QAM order must be a square power of two (for example, 4 or 16)")
    return side, bits_per_symbol // 2, bits_per_symbol


def qam_modulate(bits: np.ndarray, order: int) -> np.ndarray:
    """Map groups of bits to unit-average-energy square-QAM symbols."""
    side, bits_per_axis, bits_per_symbol = _qam_dimensions(order)
    bits = np.asarray(bits)
    if bits.shape[-1] != bits_per_symbol or np.any((bits != 0) & (bits != 1)):
        raise ValueError(f"bits must end in {bits_per_symbol} binary values")

    axis_weights = 1 << np.arange(bits_per_axis - 1, -1, -1)
    in_phase_index = bits[..., :bits_per_axis] @ axis_weights
    quadrature_index = bits[..., bits_per_axis:] @ axis_weights
    levels = 2 * np.arange(side) - (side - 1)
    scale = math.sqrt((2.0 / 3.0) * (order - 1))
    return (levels[in_phase_index] + 1j * levels[quadrature_index]) / scale


def qam_demodulate(symbols: np.ndarray, order: int) -> np.ndarray:
    """Hard-decision demodulation inverse to :func:`qam_modulate`."""
    side, bits_per_axis, bits_per_symbol = _qam_dimensions(order)
    symbols = np.asarray(symbols)
    scale = math.sqrt((2.0 / 3.0) * (order - 1))
    in_phase_index = np.rint((symbols.real * scale + side - 1) / 2).astype(int)
    quadrature_index = np.rint((symbols.imag * scale + side - 1) / 2).astype(int)
    in_phase_index = np.clip(in_phase_index, 0, side - 1)
    quadrature_index = np.clip(quadrature_index, 0, side - 1)

    shifts = np.arange(bits_per_axis - 1, -1, -1)
    in_phase_bits = (in_phase_index[..., None] >> shifts) & 1
    quadrature_bits = (quadrature_index[..., None] >> shifts) & 1
    return np.concatenate((in_phase_bits, quadrature_bits), axis=-1).reshape(
        symbols.shape + (bits_per_symbol,)
    )
