"""Small, generic flat-fading MIMO data generator."""

from dataclasses import dataclass

import numpy as np

from .qam import qam_modulate


@dataclass(frozen=True)
class MimoBatch:
    """One batch of uncoded MIMO symbols and received samples."""

    received: np.ndarray
    channel: np.ndarray
    transmitted: np.ndarray
    bits: np.ndarray
    noise_variance: float


def simulate_flat_fading(
    rng: np.random.Generator,
    frames: int,
    receive_antennas: int,
    transmit_streams: int,
    snr_db: float,
    modulation: int = 4,
) -> MimoBatch:
    """Generate iid Rayleigh flat-fading samples with complex AWGN.

    The channel coefficients have unit average power. ``snr_db`` sets the
    complex noise variance for unit-average-energy transmitted symbols.
    """
    if frames <= 0 or receive_antennas <= 0 or transmit_streams <= 0:
        raise ValueError("frames and antenna/stream counts must be positive")

    bits_per_symbol = int(np.log2(modulation))
    bits = rng.integers(
        0, 2, size=(frames, transmit_streams, bits_per_symbol), dtype=np.int8
    )
    transmitted = qam_modulate(bits, modulation)
    channel = (
        rng.standard_normal((frames, receive_antennas, transmit_streams))
        + 1j * rng.standard_normal((frames, receive_antennas, transmit_streams))
    ) / np.sqrt(2.0)
    noise_variance = 10.0 ** (-snr_db / 10.0)
    noise = np.sqrt(noise_variance / 2.0) * (
        rng.standard_normal((frames, receive_antennas))
        + 1j * rng.standard_normal((frames, receive_antennas))
    )
    received = np.einsum("bij,bj->bi", channel, transmitted) + noise
    return MimoBatch(received, channel, transmitted, bits, noise_variance)
