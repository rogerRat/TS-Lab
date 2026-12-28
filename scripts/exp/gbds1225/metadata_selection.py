"""Generate metadata-only and source-balanced controls from the frozen source pool."""
from collections import defaultdict
import json
import time

import numpy as np

from preflight import BATCH as DATA_BATCH, PROJECT, ROOT, configuration, destination, save_indices
from configs.logger import configure_logger, format_duration
from scripts.tools.exp_runtime.run import complete, stage, write_json
from task_domains import PATH


BATCH = "gbds1225-rq1-1/chronos-metadata-selection-v1"


def balanced_sample(libraries, quotas, rng):
    if set(libraries) != set(quotas):
        raise ValueError("Unexpected source libraries")
    blocks = [rng.choice(libraries[key], count, replace=False)
              for key, count in sorted(quotas.items())]
    return rng.permutation(np.concatenate(blocks))


def main():
    started = time.monotonic()
    cfg = configuration()
    output = destination(BATCH)
    output.mkdir(parents=True, exist_ok=True)
    data = destination(DATA_BATCH)
    logger = configure_logger("gbds1225-metadata-selection", PROJECT, "metadata-selection", "setup",
                              script_stage_format=True)
    contract = cfg["source_definition"]
    budget = contract["selection_count"]
    quotas = contract["source_balanced"]["quotas"]
    if sum(quotas.values()) != budget or budget != json.loads((data / "manifest.json").read_text())["selection_count"]:
        raise ValueError("Frozen source quotas and candidate budget do not match")
    trajectories = json.loads((ROOT / contract["manifest_path"]).read_text())["trajectories"]
    lookup = json.loads((ROOT / "configs/data/src_metadata_map.json").read_text())["subsets"]
    tasks = json.loads(PATH.read_text())["tasks"]
    seeds = cfg["training_seeds"]
    logger.info("stage=config seeds=%s budget=%d tasks=%d", seeds, budget, len(tasks))
    with stage(logger, "read-candidates"):
        with np.load(data / "source_window_ids.npz", allow_pickle=False) as archive:
            ids = archive["ids"]
        tracks = ids[:, 0]
        meta = [lookup[f"{track['source']}/{track['subset']}"] for track in trajectories]
        labels = {field: np.array([item[field] for item in meta])[tracks] for field in ("domain", "frequency")}
        by_library = np.array([item["source"] for item in trajectories])[tracks]
        libraries = {key: np.flatnonzero(by_library == key) for key in np.unique(by_library)}
        populations = {
            field: {value: np.flatnonzero(values == value) for value in np.unique(values)}
            for field, values in labels.items()
        }
    with stage(logger, "source-balanced"):
        counts = {}
        for seed in seeds:
            rows = balanced_sample(libraries, quotas, np.random.default_rng(seed))
            save_indices(output / f"source-balanced-seed-{seed}.npz", rows=rows, ids=ids[rows])
            keys, numbers = np.unique(by_library[rows], return_counts=True)
            counts[str(seed)] = dict(zip(keys.tolist(), numbers.tolist(), strict=True))
    results = defaultdict(dict)
    for number, case in enumerate(cfg["task_definitions"], 1):
        code = f"{number:02d}"
        folder = output / code
        folder.mkdir(exist_ok=True)
        with stage(logger, f"select-{code}"):
            for method, field, target in (
                ("meta-domain", "domain", tasks[code]["coarse"]),
                ("meta-freq", "frequency", tasks[code]["frequency_bin"]),
            ):
                eligible = populations[field][target]
                if not len(eligible):
                    raise ValueError(f"No matching candidate windows for {code}/{method}")
                count = min(len(eligible), budget)
                for seed in seeds:
                    rows = np.random.default_rng(seed).choice(eligible, count, replace=False)
                    save_indices(folder / f"{method}-seed-{seed}.npz", rows=rows, ids=ids[rows])
                unknown = len(populations[field].get("unknown", ()))
                results[code][method] = dict(target=target, eligible=len(eligible), selected=count,
                                             unknown_excluded=unknown, unknown_share=unknown / len(ids))
            complete(folder)
    write_json(output / "manifest.json", dict(
        tasks=dict(results), seeds=seeds, budget=budget, source_balanced=counts,
        unknown_policy="Exclude unknown labels from metadata filters; retain them in source-balanced control.",
        balance_policy=contract["source_balanced"]["policy"],
        source_manifest=contract["manifest_path"], pool_windows=len(ids),
    ))
    complete(output)
    logger.info("stage=summary elapsed=%s output=%s", format_duration(time.monotonic() - started), output)


if __name__ == "__main__":
    main()
