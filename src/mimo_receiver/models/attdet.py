"""Extension point for a paper-inspired attention-based MIMO detector."""

import numpy as np


class AttDet:
    """Interface scaffold; the learned AttDet computation is not implemented.

    A future implementation can accept batches of received vectors with shape
    ``(batch, receive_antennas)`` and channel matrices with shape
    ``(batch, receive_antennas, transmit_streams)``.
    """

    def forward(self, received: np.ndarray, channel: np.ndarray) -> np.ndarray:
        """Return one estimated symbol per transmit stream."""
        raise NotImplementedError(
            "AttDet is an implementation extension point; no trained model is included"
        )
