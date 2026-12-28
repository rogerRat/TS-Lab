"""Choose the lowest-cosine different-domain reference for each Chronos task."""
import json
import time

import numpy as np

from preflight import BATCH as DATA_BATCH, PROJECT, destination
from configs.logger import configure_logger, format_duration
from gradient_cache import BATCH as CACHE
from queue_plan import SCORES
from reference_stability import cached_vectors
from scripts.tools.exp_runtime.run import complete, stage, write_json
from task_domains import PATH


BATCH = "gbds1225-rq2-1/chronos-wrong-ref-v1"
PLAN = f"{BATCH}/reference-map"


def main():
    started = time.monotonic()
    output = destination(PLAN)
    output.mkdir(parents=True, exist_ok=True)
    logger = configure_logger("gbds1225-wrong-ref", PROJECT, "wrong-ref", "setup",
                              script_stage_format=True)
    tasks = json.loads(PATH.read_text())["tasks"]
    codes = list(tasks)
    fine = np.array([tasks[code]["fine"] for code in codes])
    cache = destination(CACHE) / "ckpt-500/history"
    logger.info("stage=config point=500 tasks=%d", len(codes))
    with stage(logger, "reference-means"):
        with np.load(destination(DATA_BATCH) / "task_window_ids.npz", allow_pickle=False) as task_ids:
            vectors = np.stack([
                cached_vectors(cache / f"{code}.npz", task_ids[f"{code}_history"]).mean(axis=0, dtype=np.float64)
                for code in codes
            ])
        norms = np.linalg.norm(vectors, axis=1)
        if (norms == 0).any() or not np.isfinite(norms).all():
            raise ValueError("Missing finite nonzero reference mean")
        vectors /= norms[:, None]
        similarities = vectors @ vectors.T
    with stage(logger, "publish"):
        mapping = {}
        for index, code in enumerate(codes):
            eligible = np.flatnonzero(fine != fine[index])
            other = eligible[np.argmin(similarities[index, eligible])]
            donor = codes[other]
            selection = f"{SCORES}/{donor}/point500-max-cos.npz"
            if not destination(selection).is_file():
                raise FileNotFoundError(selection)
            mapping[code] = dict(donor=donor, donor_domain=str(fine[other]), task_domain=str(fine[index]),
                                 cosine=float(similarities[index, other]), selection=selection)
        write_json(output / "mapping.json", mapping)
        complete(output)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), output)


if __name__ == "__main__":
    main()
