# External selection methods

This directory owns all external data-selection baselines as peer Python packages:

- `less/`, `lp_mirror/`, `logra/`, `rds_plus/`, `loss_guided/`, `ts_attr/`, `tsds/`, `ltsv/`:
  one independent peer package per method. Each owns `algorithms.py` (core kernels
  or Option-A official-repo adapter) and `contract.py` (pinned upstream source and
  fidelity disclosure).
- `contracts.py`: unified provenance registry across all external methods.
- `runners.py`, `common.py`, `_contracts.py`: shared dispatchers, helpers, and schema.

Experiment scripts under `scripts/exp/` only orchestrate data/cache I/O and delegate
all selection kernels to `baselines.<method>.algorithms`.
