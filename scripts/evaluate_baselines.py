#!/usr/bin/env python3
"""Run ZF and MMSE on a generic flat-fading MIMO batch."""

import argparse

import numpy as np

from baselines import mmse_detect, zf_detect
from mimo_receiver.data import simulate_flat_fading
from mimo_receiver.evaluation import bit_error_rate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=1000)
    parser.add_argument("--receive-antennas", type=int, default=4)
    parser.add_argument("--transmit-streams", type=int, default=2)
    parser.add_argument("--snr-db", type=float, default=10.0)
    parser.add_argument("--modulation", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    batch = simulate_flat_fading(
        np.random.default_rng(args.seed),
        args.frames,
        args.receive_antennas,
        args.transmit_streams,
        args.snr_db,
        args.modulation,
    )
    zf = zf_detect(batch.received, batch.channel)
    mmse = mmse_detect(batch.received, batch.channel, batch.noise_variance)
    print(f"ZF BER:   {bit_error_rate(batch.bits, zf, args.modulation):.6f}")
    print(f"MMSE BER: {bit_error_rate(batch.bits, mmse, args.modulation):.6f}")


if __name__ == "__main__":
    main()
