"""Training-loop extension point for learned detectors."""


def train_detector(config: dict) -> None:
    """Train a detector once a model and dataset pipeline are implemented."""
    raise NotImplementedError(
        "The training loop is not implemented; see README.md for the project scope"
    )
