"""Metrics for uncoded detector experiments."""

import numpy as np

from mimo_receiver.data.qam import qam_demodulate


def bit_error_rate(reference_bits: np.ndarray, estimated_symbols: np.ndarray, order: int) -> float:
    """Compute hard-decision BER against transmitted bits."""
    reference_bits = np.asarray(reference_bits)
    estimated_bits = qam_demodulate(estimated_symbols, order)
    if reference_bits.shape != estimated_bits.shape:
        raise ValueError("reference bits and estimated symbols have incompatible shapes")
    if reference_bits.size == 0:
        raise ValueError("BER is undefined for an empty bit array")
    return float(np.count_nonzero(reference_bits != estimated_bits) / reference_bits.size)
