# TS-Lab infrastructure

[按研究问题浏览实验结果](exp/research-tree/README.md)。

Use the Conda profiles in `scripts/env/` to prepare the model and
benchmark dependencies. The main profile is installed with
`bash _install.sh --env main`. From the checkout root, activate the
profile. The main environment is `lead`. Model and benchmark profiles use
`lead-chronos2`, `lead-moirai2`, `lead-sundial`, `lead-timemoe`, `lead-timerxl`,
`lead-timesfm`, and `lead-time`.

| Stage | Entry point |
| --- | --- |
| Fetch datasets and models, load shards, and deduplicate | `python -m scripts.tools.assets <stage> --help` |
| Compute and cache projected gradients | `python -m scripts.tools.grad_cache --config <yaml>` |
| Match reference and source gradients, then select source windows | `python -m scripts.tools.select --config <yaml>` |
| Select with precomputed scores and optional groups | `python -m scripts.tools.select_static --help` |
| Warm-up or fine-tune a model | `python -m scripts.tools.warmup --config <yaml>` or `python -m scripts.tools.train --config <yaml>` |
| Evaluate a saved checkpoint | `python -m scripts.tools.eval --config <yaml>` |
| Run configured stages in order | `python -m scripts.tools.run --config <yaml>` |

See [configuration examples](../configs/tools/README.md) and the
[pipeline template](../configs/tools/pipeline_template.yaml). Set the
stage paths to the actual input and output files. For fixed-window
selection, pass the selector's `selection.npz` as training's
`data.windows`. Pass the exported training checkpoint to evaluation.
The gradient cache tool requires an archive with `windows` and
`window_ids`. The selector manages its own fragment-keyed cache.
Cached-gradient replay consumes an existing per-trajectory
`gradient_sketches.npy`, `manifest.json`, and `.complete` store.

Store datasets, generated outputs, and logs under `data/`, `outputs/`,
and `logs/`. On AutoDL these paths can link into the data disk.

Each experiment uses one batch with the same name. Store its configuration in
`configs/exp/<experiment>/`, executable scripts in `scripts/exp/<experiment>/`,
and generated products in `outputs/<experiment>/`.

Chronos-2 training uses the shared Conda environment `lead-chronos2`. Its
dependency locks are in `requ/project/chronos2-training/`. To build a new
prefix, run `bash scripts/env/rebuild_chronos2_training.sh /path/to/envs/lead-chronos2`.
When using the rebuilt runtime directly, run from the project root with
`PYTHONPATH="$PWD/src:$PWD"` to load this checkout.

- [lead-v0-gradient-alignment](exp/lead-v0-gradient-alignment/exp.md)
- [lead-method-search](exp/lead-method-search/exp.md)
