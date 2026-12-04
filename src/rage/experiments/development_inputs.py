"""Read and write packed time-series fragment archives."""

import numpy as np

from rage.core import TimeSeriesFragment


def save_fragments(path, fragments):
    lengths = [len(f.data) for f in fragments]
    np.savez_compressed(path, values=np.concatenate([f.data for f in fragments]),
        offsets=np.cumsum([0] + lengths), ids=np.array([f.fragment_id for f in fragments]),
        entities=np.array([f.entity_id for f in fragments]))


def load_fragments(path):
    with np.load(path) as d:
        # NPZ indexing decompresses on every access; materialize the packed
        # values once, not once per trajectory in the full source pool.
        values, offsets, entities, ids = d['values'], d['offsets'], d['entities'], d['ids']
    return [TimeSeriesFragment(values[lo:hi].copy(), entity_id=str(entity), fragment_id=int(fid))
            for lo, hi, entity, fid in zip(offsets[:-1], offsets[1:], entities, ids)]
