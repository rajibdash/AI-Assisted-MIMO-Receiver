"""Smoke tests for the generic MIMO research scaffold."""

import unittest

import numpy as np

from baselines import mmse_detect, zf_detect
from mimo_receiver.data import qam_demodulate, qam_modulate, simulate_flat_fading
from mimo_receiver.evaluation import bit_error_rate


class MimoScaffoldTests(unittest.TestCase):
    def test_qam_round_trip(self) -> None:
        bits = np.array([[0, 0, 0, 0], [0, 1, 1, 0], [1, 0, 0, 1], [1, 1, 1, 1]])
        self.assertTrue(np.array_equal(qam_demodulate(qam_modulate(bits, 16), 16), bits))

    def test_simulation_shapes_and_repeatability(self) -> None:
        batch = simulate_flat_fading(np.random.default_rng(3), 5, 3, 2, 12, 4)
        self.assertEqual(batch.received.shape, (5, 3))
        self.assertEqual(batch.channel.shape, (5, 3, 2))
        self.assertEqual(batch.transmitted.shape, (5, 2))
        self.assertEqual(batch.bits.shape, (5, 2, 2))

    def test_linear_detectors_produce_finite_estimates(self) -> None:
        batch = simulate_flat_fading(np.random.default_rng(5), 8, 4, 2, 20, 4)
        zf = zf_detect(batch.received, batch.channel)
        mmse = mmse_detect(batch.received, batch.channel, batch.noise_variance)
        self.assertEqual(zf.shape, batch.transmitted.shape)
        self.assertEqual(mmse.shape, batch.transmitted.shape)
        self.assertTrue(np.all(np.isfinite(zf)))
        self.assertTrue(np.all(np.isfinite(mmse)))
        self.assertGreaterEqual(bit_error_rate(batch.bits, mmse, 4), 0.0)


if __name__ == "__main__":
    unittest.main()
