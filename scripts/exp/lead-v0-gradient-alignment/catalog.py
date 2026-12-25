"""Screen pinned TIME and FEV tasks for the fixed LEAD protocol."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import yaml

from data import normalized, read_fev, read_time

TIME_CONFIG = Path("third_parties/TIME/src/timebench/config/datasets.yaml")
FEV_CONFIG = Path("third_parties/fev/benchmarks/fev_bench/tasks.yaml")
FEV_DATA = Path("data/bench/fev/datasets/lead-full")
ROOT = Path("outputs/lead-v0-gradient-alignment/provenance/task-registration")
PROTOCOL = Path("configs/exp/lead-v0-gradient-alignment/lead-v0-gradient-alignment.yaml")


def reasons_to_exclude(name, source_subsets):
    aliases = {normalized(name.split("/")[0]), normalized(re.sub(r"_\d+[a-z]+$", "",
                                                                 name.lower()))}
    # Confirmed dataset aliases shared with src-8192.
    aliases.update({"m4"} if any(key.startswith("m4") for key in aliases) else ())
    source_aliases = {
        "londonsmartmeters": {"monashlondonsmartmeters"},
        "traffic": {"traffichourly", "monashtraffic"},
        "electricity": {"electricity15min", "monashelectricityhourly"},
        "solarpower": {"solar", "solar1h", "solar10minutes"},
        "fredmd": {"fredmd", "monashfredmd"},
        "fredmd2025": {"fredmd", "monashfredmd"},
    }
    aliases.update(value for key in tuple(aliases) for value in source_aliases.get(key, ()))
    for subset in source_subsets:
        identity = normalized(subset)
        if any(identity == alias or identity == "monash" + alias for alias in aliases) or (
                "m4" in aliases and identity.startswith("m4")):
            return "known source overlap"
    return None


def inspect(key, definition, base, source_subsets):
    name = definition.get("time", definition.get("fev", {}).get("dataset_config"))
    overlap = reasons_to_exclude(name, source_subsets)
    if overlap:
        return {"id": key, "status": overlap}
    if definition["benchmark"] == "time":
        if name in base["tasks"]:
            return {"id": key, "status": "already run"}
        if definition["split"]["test"] < base["horizon"]:
            return {"id": key, "status": "native test has fewer than 64 points"}
        cfg = dict(base, tasks={name: definition["split"]})
        read = lambda: read_time(Path(base["time_root"]), name, cfg)
    else:
        if definition["fev"]["horizon"] * definition["fev"]["num_windows"] < base["horizon"]:
            return {"id": key, "status": "native test has fewer than 64 points"}
        if not definition["files"] or not all(Path(path).is_file() for path in definition["files"]):
            return {"id": key, "status": "data unavailable"}
        read = lambda: read_fev(definition, base)
    try:
        history, test, scales, details = read()
    except (KeyError, TypeError, ValueError, OSError) as exc:
        return {"id": key, "status": str(exc)}
    if not np.any(scales[test.ids[:, 0]] > 0):
        return {"id": key, "status": "no positive MASE scale in rolling test"}
    return dict(id=key, status="eligible", history=len(history), test=len(test),
                series=len(details), definition=definition)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time-only", action="store_true")
    args = parser.parse_args()
    base = yaml.safe_load(PROTOCOL.read_text())
    source_subsets = {row["subset"] for row in
                      json.loads((Path(base["source"]) / "manifest.json").read_text())["trajectories"]}
    entries, aliases = [], []
    for name, spec in yaml.safe_load(TIME_CONFIG.read_text())["datasets"].items():
        terms = [term for term, value in spec.items()
                 if isinstance(value, dict) and "prediction_length" in value]
        if not terms:
            continue
        split = dict(validation=spec.get("val_length", 0), test=spec["test_length"])
        entries.append((f"time/{name}", dict(benchmark="time", time=name, split=split)))
        aliases.append(dict(id=f"time/{name}", native_terms=terms))
    if not args.time_only:
        manifest = json.loads((FEV_DATA / "manifest.json").read_text())
        if manifest["revision"] != "d3e7e720f4158eab03ebcb021f1cce779cd92acc":
            raise ValueError("FEV data revision mismatch")
        for index, spec in enumerate(yaml.safe_load(FEV_CONFIG.read_text())["tasks"], 1):
            files = [str(FEV_DATA / path) for path in manifest["configs"][spec["dataset_config"]]]
            entries.append((f"fev/{index:03d}-{spec['dataset_config']}",
                            dict(benchmark="fev", fev=spec, files=files)))
    results = []
    for key, definition in entries:
        row = inspect(key, definition, base, source_subsets)
        results.append(row)
        print(key, row["status"], row.get("history", ""), row.get("test", ""), flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / ("catalog-time.json" if args.time_only else "catalog.json")
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(dict(rows=results, time_native_terms=aliases), indent=2) + "\n")
    pending.replace(path)


if __name__ == "__main__":
    main()
