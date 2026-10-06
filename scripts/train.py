#!/usr/bin/env python3
"""Placeholder entrypoint for future learned-detector training."""

import argparse

from mimo_receiver.training.trainer import train_detector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a future training config")
    args = parser.parse_args()
    try:
        train_detector({"config": args.config})
    except NotImplementedError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
