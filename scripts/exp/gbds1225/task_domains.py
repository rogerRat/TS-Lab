"""Freeze benchmark identity, official domains, and the research-domain mapping."""
import ast
from itertools import combinations
import json
import re

import pyarrow.parquet as pq
import yaml

from preflight import ROOT, configuration


NOTICE = "CRITICAL FROZEN CONFIGURATION - DO NOT DELETE OR MODIFY WITHOUT USER APPROVAL"
COARSE = {
    "traffic": "transport",
    "water-marine": "environment",
    "electricity-load": "energy",
    "electricity-price": "energy",
    "air-quality": "environment",
    "wind": "energy",
    "solar": "energy",
    "retail": "retail",
    "port": "transport",
    "finance": "finance",
}
DOMAINS = {
    "traffic": ("01",),
    "water-marine": ("02", "03", "05", "09", "11", "13", "15"),
    "electricity-load": ("04", "06", "07", "08", "10", "12", "14", "25", "27"),
    "electricity-price": ("16", "18", "20", "22", "23", "24"),
    "air-quality": ("17",),
    "wind": ("19",),
    "solar": ("21", "30", "32"),
    "retail": ("26", "28"),
    "port": ("29",),
    "finance": ("31",),
}

SOURCE = "scripts/exp/gbds1225/task_domains.py"
TIME_CONFIG = "configs/eval/time/official_all.yaml"
FEV_CONFIG = "configs/eval/fev/default.yaml"
FEV_OFFICIAL = "third_parties/fev/benchmarks/fev_bench/tasks.yaml"
PATH = ROOT / "configs/data/task_domains.json"


def write_frozen(path, payload):
    pending = path.with_suffix(".partial")
    data = {"notice": NOTICE, "status": "frozen", **payload}
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="ascii")
    pending.replace(path)


def time_domains(path):
    domain = None
    result = {}
    for line in path.read_text().splitlines():
        heading = re.fullmatch(r"\s*#{5,}\s+([\w -]+?)\s+#{5,}\s*", line)
        if heading:
            domain = heading[1]
        task = re.fullmatch(r"  ([^\s:]+/[^\s:]+):\s*", line)
        if task and domain:
            result[task[1]] = domain
    return result


def fev_frequency(file):
    parquet = pq.ParquetFile(ROOT / file)
    batch = next(parquet.iter_batches(batch_size=1, columns=["timestamp"]))
    timestamps = batch.column(0)[0].as_py()
    intervals = {(b - a).total_seconds() for a, b in zip(timestamps[:128], timestamps[1:129])}
    if len(intervals) != 1:
        raise ValueError(f"Irregular or missing FEV frequency metadata: {file}")
    seconds = intervals.pop()
    return {900: "15T", 1800: "30T", 3600: "1H", 86400: "1D"}[seconds]


def frequency_bin(raw):
    if raw.endswith("T"):
        return "<1H"
    return {"H": "1H", "1H": "1H", "D": ">=1D", "1D": ">=1D"}[raw]


def freeze():
    domains = DOMAINS
    if set(domains) != set(COARSE):
        raise ValueError("Coarse mapping does not cover all fine domains")
    by_task = {code: domain for domain, codes in domains.items() for code in codes}
    cfg = configuration()
    expected = {f"{i:02d}" for i in range(1, len(cfg["task_definitions"]) + 1)}
    if set(by_task) != expected or sum(map(len, domains.values())) != len(expected):
        raise ValueError("Fine domains do not uniquely cover the frozen tasks")
    pairs = [a == b for a, b in combinations(by_task.values(), 2)]
    if (sum(pairs), len(pairs) - sum(pairs)) != (76, 420):
        raise ValueError("Domain counts differ from the predeclared pair counts")
    time_info = yaml.safe_load((ROOT / TIME_CONFIG).read_text())["bench_config"]["source"]
    time_path = time_info["datasets_yaml"]
    sections = time_domains(ROOT / time_path)
    official_fev = {
        task["dataset_config"]: task
        for path in (FEV_CONFIG, FEV_OFFICIAL)
        for task in yaml.safe_load((ROOT / path).read_text())["tasks"]
    }
    tasks = {}
    for i, case in enumerate(cfg["task_definitions"], 1):
        code = f"{i:02d}"
        fine = by_task[code]
        definition = case["definition"]
        benchmark = definition["benchmark"].upper()
        if benchmark == "TIME":
            identifier = definition["time"]
            official_domain = sections[identifier]
            raw = identifier.rsplit("/", 1)[1]
            domain_source = time_path
            frequency_source = identifier
        else:
            official = official_fev[definition["fev"]["dataset_config"]]
            official_domain = official.get("domain")
            frequency_source = definition["files"][0]
            raw = fev_frequency(frequency_source)
            domain_source = FEV_OFFICIAL
        tasks[code] = dict(
            task=case["id"], benchmark=benchmark, official_domain=official_domain,
            official_domain_source=domain_source, frequency_raw=raw, frequency_bin=frequency_bin(raw),
            frequency_source=frequency_source, fine=fine, coarse=COARSE[fine])
    write_frozen(PATH, dict(
        source=SOURCE, tasks=tasks, fine_to_coarse=COARSE, same_domain_pairs=76,
        different_domain_pairs=420,
        official_domain_notes={
            "TIME": "Verbatim category headings in the pinned official dataset registry.",
            "FEV": "Null where the pinned benchmark task configuration has no official domain field.",
        }))
