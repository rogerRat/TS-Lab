"""Fetch the pinned source files for full FEV task screening."""
import argparse
import fnmatch
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep

import requests
import yaml

ROOT = Path("data/bench/fev/datasets/lead-full")
ROOT.mkdir(parents=True, exist_ok=True)
HUB = "https://hf-mirror.com"
REPO = "autogluon/fev_datasets"
REVISION = "d3e7e720f4158eab03ebcb021f1cce779cd92acc"
tasks = yaml.safe_load(Path("third_parties/fev/benchmarks/fev_bench/tasks.yaml").read_text())["tasks"]
metadata = requests.get(f"{HUB}/api/datasets/{REPO}/revision/{REVISION}", timeout=20)
metadata.raise_for_status()
metadata = metadata.json()
assert metadata["sha"] == REVISION
names = [row["rfilename"] for row in metadata["siblings"]]
mapping = {
    item["config_name"]: sorted({name for rule in item["data_files"] for name in names
                                if fnmatch.fnmatch(name, rule["path"]) and name.endswith(".parquet")})
    for item in metadata["cardData"]["configs"]
}
mapping = {task["dataset_config"]: mapping[task["dataset_config"]] for task in tasks}
def fetch(name):
    dest = ROOT / name
    if dest.is_file():
        return name, None
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending = dest.with_suffix(".partial")
    for retry in range(3):
        try:
            with requests.get(f"{HUB}/datasets/{REPO}/resolve/{REVISION}/{name}",
                              timeout=(12, 40), stream=True) as response:
                response.raise_for_status()
                with pending.open("wb") as file:
                    for chunk in response.iter_content(1024 * 1024):
                        file.write(chunk)
            pending.replace(dest)
            return name, None
        except requests.RequestException as exc:
            if retry == 2:
                return name, str(exc).split(" for url")[0]
            sleep(1 + retry)
def publish(failed, name):
    record = {"repo": REPO, "revision": REVISION, "configs": mapping, "failed": failed}
    pending = ROOT / name
    pending.write_text(json.dumps(record, indent=2) + "\n")
    pending.replace(ROOT / "manifest.json")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--publish-ready", action="store_true",
                    help="Publish if all files relevant to 64-point screening are present")
args = parser.parse_args()
if args.publish_ready:
    needed = {name for task in tasks if task["horizon"] * task["num_windows"] >= 64
              for name in mapping[task["dataset_config"]]}
    missing = sorted(name for name in needed if not (ROOT / name).is_file())
    if missing:
        parser.exit(1, f"Waiting for relevant files: {missing}\n")
    publish({}, "screening-manifest.partial")
else:
    files = sorted({name for entries in mapping.values() for name in entries})
    failed = {}
    with ThreadPoolExecutor(max_workers=8) as executor:
        for i, (name, error) in enumerate(executor.map(fetch, files), 1):
            print(f"FEV download {i}/{len(files)} {name}: {error or 'ready'}", flush=True)
            if error:
                failed[name] = error
    publish(failed, "manifest.partial")
