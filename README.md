# AI-Assisted-MIMO-Receiver

An extensible Python scaffold for exploring AI-assisted multiple-input
multiple-output (MIMO) detection. It provides a small flat-fading simulation,
working zero-forcing (ZF) and minimum mean-square-error (MMSE) baselines, and
clear extension points for a learned detector and experiment tooling.

This repository is research scaffolding, not a reproduced implementation of a
complete 5G receiver. In particular, it does not currently implement PUCCH or
PUSCH processing, channel coding, a trained AI model, or 3GPP conformance.

## Motivation

Classical linear detectors are simple, interpretable reference points, but
their performance can degrade when streams interfere strongly. Learned
detectors may adapt to such conditions, while a purely data-driven model can
discard useful structure in the signal model. A hybrid, model-driven approach
can use known channel and signal-processing information alongside learned
refinement. ZF and MMSE in this repository establish reproducible baselines
before such a detector is implemented.

## Paper-inspired direction

The associated paper introduces AttDet, a Transformer-inspired MIMO detector.
As described in its abstract, it represents each transmit layer as a token,
uses lightweight self-attention with queries and keys derived from the
estimated channel, initializes values from matched-filter outputs, and
iteratively refines those values. The abstract reports link-level simulations
with realistic 5G channel models and high-order, mixed QAM modulation and
coding schemes.

These points describe the research direction, not functionality already
implemented here. The paper's full architecture, training procedure, and
simulation settings have not been reproduced in this scaffold; no performance
claims are made for this repository.

## Expected experiment workflow

1. Configure a generic MIMO link (stream/antenna counts, QAM order, SNR range,
   and number of frames).
2. Generate transmitted symbols, flat-fading channel realizations, and noise.
3. Evaluate ZF and MMSE on the same generated samples.
4. Add a trained detector and compare its symbol/bit error rates against those
   baselines under identical conditions.
5. For PUCCH/PUSCH studies, replace or extend the generic simulator with the
   appropriate waveform, resource mapping, channel estimation, coding, and
   link-level procedures before drawing standards-specific conclusions.

The included simulator and baselines are intentionally small examples, not a
full link-level evaluation framework.

## Repository structure

```text
.
├── baselines/                 # Classical ZF and MMSE detectors
├── configs/                   # JSON experiment templates
├── docs/                      # Design and implementation notes
│   └── papers/                # Reference PDFs (see docs/papers/README.md)
├── mlops/                     # Lightweight local JSONL experiment tracking
├── scripts/                   # Training and baseline-evaluation entrypoints
├── src/mimo_receiver/
│   ├── data/                  # QAM mapping and flat-fading data generation
│   ├── evaluation/            # Error-rate metrics
│   ├── models/                # AttDet implementation extension point
│   ├── training/              # Training-loop extension point
│   └── utils/                 # Shared utilities
├── tests/                     # Standard-library smoke tests
├── pyproject.toml             # Package metadata and NumPy dependency
└── README.md
```

## Setup

Python 3.10 or later is required. Install the package and its NumPy dependency
in editable mode:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
python -m pip install -e .
```

## Usage

Run the generic baseline experiment from the repository root:

```bash
python scripts/evaluate_baselines.py --frames 1000 --snr-db 10 --modulation 16
```

The output reports uncoded bit-error rate (BER) for ZF and MMSE over generated
flat-fading samples. `--help` lists the available options. The model and
training entrypoints expose the intended interfaces but explicitly report that
the learned detector/training loop is not implemented yet.

## Experiments and configuration

`configs/baseline.json` is a starting template for generic link experiments.
The baseline script accepts its key parameters as CLI options so that a run
can be reproduced directly from its command. `mlops.tracking.ExperimentTracker`
can append JSON-serializable parameter and metric records to a local JSONL
file; it does not require or contact an external tracking service.

For PUCCH/PUSCH or other realistic link-level work, record the waveform,
channel, estimation, coding, modulation, and receiver assumptions alongside
each run. The current flat-fading simulator does not model those features.

## Evaluation and tests

Run the smoke tests with the standard library:

```bash
python -m unittest discover -s tests -v
```

The tests cover QAM round-tripping, simulation output shapes, and execution of
both linear baselines. BER results from the included example should be treated
only as checks of the scaffold, not as a reproduction of the paper's results.

## Citation and reference

The research direction is inspired by:

> “A Transformer Inspired AI-based MIMO receiver,” arXiv:2510.20363v1, 2025.
> [https://arxiv.org/abs/2510.20363](https://arxiv.org/abs/2510.20363)
> (local copy: [`docs/papers/2510.20363v1.pdf`](docs/papers/2510.20363v1.pdf))

See [`docs/papers/README.md`](docs/papers/README.md) for all reference papers.
> https://www.sharetechnote.com/html/5G/5G_LTM.html

This repository is independent implementation scaffolding inspired by that
work. It is not the authors' official implementation and does not claim to
reproduce the paper's model or reported results.
