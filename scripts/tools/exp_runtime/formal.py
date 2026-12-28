"""Task dataset loading helpers shared across experiment scripts."""
from __future__ import annotations

from configs.paths import project_path
from .data import read_fev, read_time


def read_task(definition, config, *, history_only=False):
    if definition["benchmark"] == "fev":
        return read_fev(definition, config, history_only=history_only)
    name = definition["time"]
    return read_time(
        project_path(config["time_root"]),
        name,
        dict(config, tasks={name: definition["split"]}),
        history_only=history_only,
    )
