"""Zero-forcing and linear-MMSE detectors for single or batched samples."""

import numpy as np


def _batch_inputs(received: np.ndarray, channel: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    received = np.asarray(received)
    channel = np.asarray(channel)
    single_sample = channel.ndim == 2
    if single_sample:
        received = received[None, ...]
        channel = channel[None, ...]
    if channel.ndim != 3 or received.ndim != 2:
        raise ValueError("expected channel (batch, receive, transmit) and received (batch, receive)")
    if channel.shape[0] != received.shape[0] or channel.shape[1] != received.shape[1]:
        raise ValueError("received vectors and channel matrices have incompatible shapes")
    return received, channel, single_sample


def zf_detect(received: np.ndarray, channel: np.ndarray) -> np.ndarray:
    """Estimate transmitted symbols using the channel pseudoinverse."""
    received, channel, single_sample = _batch_inputs(received, channel)
    estimates = np.stack(
        [np.linalg.pinv(h) @ y for y, h in zip(received, channel, strict=True)]
    )
    return estimates[0] if single_sample else estimates


def mmse_detect(
    received: np.ndarray, channel: np.ndarray, noise_variance: float
) -> np.ndarray:
    """Estimate symbols with a linear MMSE regularized least-squares solve."""
    if noise_variance < 0:
        raise ValueError("noise_variance must be non-negative")
    received, channel, single_sample = _batch_inputs(received, channel)
    estimates = []
    for y, h in zip(received, channel, strict=True):
        gram = h.conj().T @ h
        rhs = h.conj().T @ y
        estimates.append(
            np.linalg.solve(gram + noise_variance * np.eye(h.shape[1]), rhs)
        )
    result = np.stack(estimates)
    return result[0] if single_sample else result
