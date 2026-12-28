"""Shared Chronos and gated Moirai protocol configuration and batch names."""

import yaml

from preflight import ROOT, configuration


MOIRAI = "moirai-2.0-small"
MOIRAI_WARMUP = "gbds1225-rq1-1/moirai-sgd-warmup-v1"
MOIRAI_CACHE = "gbds1225-rq1-1/moirai-gradient-cache-v1"
MOIRAI_PROJECTION = "gbds1225-check1/moirai-projection-20k-v1"
MOIRAI_ZERO = "gbds1225-rq1-1/moirai-zero-shot-v1"
MOIRAI_SCORES = "gbds1225-rq1-2/moirai-let-score-v1"
MOIRAI_RR = "gbds1225-rq1-2/moirai-rr-cos-score-v1"


def config_for(model):
    cfg = configuration()
    if model == "chronos":
        return cfg
    path = ROOT / "configs/models/moirai2_small.yaml"
    frozen = yaml.safe_load(path.read_text())
    for key in ("context", "horizon", "batch_size", "micro_batch_size", "training_steps", "selection_percent"):
        if cfg[key] != frozen[key]:
            raise ValueError(f"Moirai T1 protocol differs from the frozen shared data contract at {key}")
    return dict(cfg, model=MOIRAI, model_revision=frozen["revision"], lora=frozen["lora"],
                learning_rate=frozen["sgd"]["learning_rate"], warmup_seed=frozen["warmup_seed"],
                training_seeds=frozen["training_seeds"], warmup_checkpoints=frozen["warmup_checkpoints"],
                native_loss_quantiles=[i / 10 for i in range(1, 10)])


def quantiles(adapter, cfg):
    model = adapter.load()
    return list(model.quantile_levels if cfg["model"] == MOIRAI else model.chronos_config.quantiles)


def add_model_argument(parser):
    parser.add_argument("--model", choices=("chronos", "moirai"), default="chronos")
