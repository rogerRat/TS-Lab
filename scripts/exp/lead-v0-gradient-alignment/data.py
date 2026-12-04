"""Window indexing for the fixed source pool and the pinned TIME snapshot."""
from dataclasses import dataclass
from pathlib import Path
import json
import re

import numpy as np
import pyarrow as pa


def normalized(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def finite_starts(values, starts, width):
    bad = np.r_[0, np.cumsum(~np.isfinite(values))]
    return starts[bad[starts + width] == bad[starts]]


@dataclass
class WindowPool:
    values: np.ndarray
    offsets: np.ndarray
    ids: np.ndarray
    width: int

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, rows):
        names, starts = self.ids[rows].T
        locations = self.offsets[names] + starts
        return self.values[locations[..., None] + np.arange(self.width)].astype(np.float32)

    def subset(self, rows):
        return WindowPool(self.values, self.offsets, self.ids[rows], self.width)


def read_source(path: Path, config):
    metadata = json.loads((path / "manifest.json").read_text())["trajectories"]
    offsets = np.load(path / "offsets.npy", mmap_mode="r")
    values = np.load(path / "values.npy", mmap_mode="r")
    if (offsets[0] != 0 or offsets[-1] != len(values)
            or not np.array_equal(np.diff(offsets), [row["length"] for row in metadata])):
        raise ValueError("Source manifest and offsets differ")
    tasks = {normalized(task.split("/")[0]) for task in config["tasks"]}
    width = config["context"] + config["horizon"]
    indices, exclusions = [], []
    candidate_count = unknown_count = 0
    for ordinal, row in enumerate(metadata):
        left, right = offsets[ordinal:ordinal + 2]
        starts = np.arange(0, right - left - width + 1, config["source_stride"])
        candidate_count += len(starts)
        identity = normalized("/".join(row[key] for key in ("source", "subset", "series_id")))
        if any(task in identity for task in tasks):
            exclusions.append({"ordinal": ordinal, "windows": len(starts), **row})
            continue
        starts = finite_starts(values[left:right], starts, width)
        if row["source"] == "utsd":
            unknown_count += len(starts)
        indices.append(np.column_stack((np.full(len(starts), ordinal), starts)))
    ids = np.concatenate(indices)
    return WindowPool(values, offsets, ids, width), {
        "raw_candidates": candidate_count, "eligible": len(ids), "excluded": exclusions,
        "audit": "Source metadata identity and known task names; aggregate provenance remains uncertain",
        "utsd_windows": unknown_count,
    }


def time_windows(values, validation, test, context, horizon, stride):
    boundary = len(values) - test
    safe_end = boundary - validation
    if safe_end < context + horizon:
        raise ValueError("TIME sequence is too short for the requested split")
    width = context + horizon
    history = np.arange(safe_end - width, -1, -stride)[::-1]
    rolling = np.arange(boundary - context, len(values) - width + 1, stride)
    return (finite_starts(values, history, width),
            finite_starts(values, rolling, width), safe_end)


def read_time(root: Path, task, config):
    manifest = json.loads((root / "data_manifest.json").read_text())
    if manifest["repo_id"] != "Real-TSF/TIME" or manifest["revision"] != config["time_revision"]:
        raise ValueError("TIME snapshot identity mismatch")
    context, horizon = config["context"], config["horizon"]
    width = context + horizon
    series, history, test, scales, details = [], [], [], [], []
    for path in sorted((root / "dataset" / task).glob("data-*.arrow")):
        with pa.memory_map(str(path), "r") as stream:
            table = pa.ipc.open_stream(stream).read_all()
            for item, target in zip(table["item_id"], table["target"]):
                for channel, raw in enumerate(np.atleast_2d(target.as_py())):
                    values = np.asarray(raw, dtype=np.float32)
                    hist, rolling, safe_end = time_windows(
                        values, **config["tasks"][task], context=context, horizon=horizon,
                        stride=config["reference_stride"])
                    ordinal = len(series)
                    safe = values[:safe_end].astype(np.float64)
                    period = config["seasonality"]
                    differences = np.abs(safe[period:] - safe[:-period])
                    differences = differences[np.isfinite(differences)]
                    scale = float(differences.mean()) if len(differences) else 0.0
                    series.append(values)
                    scales.append(scale)
                    history.append(np.column_stack((np.full(len(hist), ordinal), hist)))
                    test.append(np.column_stack((np.full(len(rolling), ordinal), rolling)))
                    details.append({"item_id": item.as_py(), "channel": channel, "length": len(values),
                                    "safe_end": safe_end, "test_start": len(values) - config["tasks"][task]["test"],
                                    "history_windows": len(hist), "test_windows": len(rolling)})
    if not history or not sum(map(len, history)) or not sum(map(len, test)):
        raise ValueError("TIME task requires both safe history and rolling test windows")
    offsets = np.r_[0, np.cumsum([len(row) for row in series])]
    values = np.concatenate(series)
    return (WindowPool(values, offsets, np.concatenate(history), width),
            WindowPool(values, offsets, np.concatenate(test), width),
            np.asarray(scales), details)
