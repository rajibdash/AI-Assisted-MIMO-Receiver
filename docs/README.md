# Development notes

- `src/mimo_receiver/data` currently generates uncoded square-QAM symbols and
  iid flat Rayleigh channel samples; it is not a 5G waveform or channel stack.
- The AttDet and training modules are explicit extension points. Implement
  model equations and training only when their assumptions and data pipeline
  are specified and tested.
- Keep comparisons reproducible by evaluating detectors on the same channel
  and noise realizations and recording configuration with metrics.
- Add coding, channel estimation, frequency selectivity, and protocol-specific
  PUCCH/PUSCH behavior as separate, independently testable components.

## Reference papers

Reference PDFs live in [`papers/`](papers/README.md), e.g.
[`papers/2510.20363v1.pdf`](papers/2510.20363v1.pdf).
