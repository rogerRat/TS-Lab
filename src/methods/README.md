# Data selection methods

This directory owns all data-selection methods as peer Python packages:

- `lets/`, `logra/`, `lp_mirror/`, `rds_plus/`, `loss_guided/`, `ts_attr/`,
  `less/`, `tsds/`, `ltsv/`: one independent peer package per method. Each owns
  `algorithms.py` (core kernels or Option-A official-repo adapter) and
  `contract.py` (pinned upstream source and fidelity disclosure).
- `contracts.py`: unified provenance registry across all methods.
- `runners.py`, `common.py`, `_contracts.py`: shared dispatchers, helpers, and schema.

Experiment scripts under `scripts/exp/` only orchestrate data/cache I/O and delegate
selection kernels to `methods.<name>.algorithms`. `baselines/` is kept as a thin
compatibility re-export shim for legacy scripts and tests.
