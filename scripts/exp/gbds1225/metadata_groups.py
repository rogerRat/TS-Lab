"""Record audited dataset groups and recoverable source metadata."""
import json
import time

import numpy as np

from preflight import BATCH as DATA_BATCH, PROJECT, ROOT, configuration, destination
from configs.logger import configure_logger, format_duration
from scripts.tools.exp_runtime.run import stage
from task_domains import COARSE, freeze, write_frozen


SHARED_GROUPS = {
    "current_velocity": (3, 5),
    "proenfo": (4, 6, 8),
    "coastal_t_s": (9, 11, 13, 15),
    "entsoe": (10, 12, 14),
    "epf": (16, 18, 20, 22, 23, 24),
    "favorita": (26, 28),
    "solar_with_weather": (30, 32),
}
SOURCE_SUBSETS = {
    "chronos/electricity_15min": ("energy", "<1H"),
    "chronos/exchange_rate": ("finance", ">=1D"),
    "chronos/m4_daily": ("unknown", ">=1D"),
    "chronos/m4_hourly": ("unknown", "1H"),
    "chronos/m5": ("retail", ">=1D"),
    "chronos/mexico_city_bikes": ("transport", "1H"),
    "chronos/monash_australian_electricity": ("energy", "<1H"),
    "chronos/monash_electricity_hourly": ("energy", "1H"),
    "chronos/monash_fred_md": ("finance", ">=1D"),
    "chronos/monash_london_smart_meters": ("energy", "<1H"),
    "chronos/monash_pedestrian_counts": ("transport", "1H"),
    "chronos/monash_temperature_rain": ("environment", ">=1D"),
    "chronos/monash_traffic": ("transport", "1H"),
    "chronos/monash_weather": ("environment", ">=1D"),
    "chronos/solar": ("energy", "<1H"),
    "chronos/solar_1h": ("energy", "1H"),
    "chronos/taxi_30min": ("transport", "<1H"),
    "chronos/uber_tlc_hourly": ("transport", "1H"),
    "chronos/ushcn_daily": ("environment", ">=1D"),
    "chronos/weatherbench_daily": ("environment", ">=1D"),
    "chronos/weatherbench_weekly": ("environment", ">=1D"),
    "chronos/wiki_daily_100k": ("web", ">=1D"),
    "chronos/wind_farms_hourly": ("energy", "1H"),
    "lotsa/PEMS03": ("transport", "<1H"),
    "lotsa/PEMS04": ("transport", "<1H"),
    "lotsa/PEMS07": ("transport", "<1H"),
    "lotsa/PEMS08": ("transport", "<1H"),
    "monash/australian_electricity_demand": ("energy", "<1H"),
    "monash/fred_md": ("finance", ">=1D"),
    "monash/oikolab_weather": ("environment", "1H"),
    "monash/pedestrian_counts": ("transport", "1H"),
    "monash/solar_10_minutes": ("energy", "<1H"),
    "monash/traffic_hourly": ("transport", "1H"),
    "monash/weather": ("environment", ">=1D"),
    "utsd/UTSD-1G": ("unknown", "unknown"),
}


def task_groups(cfg):
    membership = {number: group for group, members in SHARED_GROUPS.items() for number in members}
    return {
        f"{number:02d}": dict(task=case["id"], group=membership.get(number, case["id"]))
        for number, case in enumerate(cfg["task_definitions"], 1)
    }


def main():
    began = time.monotonic()
    cfg = configuration()
    contract = cfg["source_definition"]
    directory = ROOT / "configs/data"
    logger = configure_logger("gbds1225-metadata-groups", PROJECT, "metadata-groups", "setup",
                              script_stage_format=True)
    with stage(logger, "check-source"):
        manifest = ROOT / contract["manifest_path"]
        trajectories = json.loads(manifest.read_text())["trajectories"]
        keys = [f"{row['source']}/{row['subset']}" for row in trajectories]
        if set(keys) != set(SOURCE_SUBSETS):
            raise ValueError("Source subsets differ from the audited metadata inventory")
        with np.load(destination(DATA_BATCH) / "source_window_ids.npz", allow_pickle=False) as data:
            counts = np.bincount(data["ids"][:, 0], minlength=len(keys))
        totals = {key: [0, 0] for key in SOURCE_SUBSETS}
        for key, count in zip(keys, counts, strict=True):
            totals[key][0] += 1
            totals[key][1] += int(count)
        source = {
            key: dict(domain=domain, frequency=frequency, trajectories=totals[key][0],
                      windows=totals[key][1])
            for key, (domain, frequency) in SOURCE_SUBSETS.items()
        }
    with stage(logger, "publish"):
        directory.mkdir(parents=True, exist_ok=True)
        freeze()
        tasks = task_groups(cfg)
        write_frozen(directory / "dataset_groups.json", dict(tasks=tasks))
        pool = contract["total_source_windows"]
        if sum(row["windows"] for row in source.values()) != pool:
            raise ValueError("Source metadata does not account for every frozen candidate")

        def totals(field):
            counts = {}
            for row in source.values():
                label = row[field]
                counts[label] = counts.get(label, 0) + row["windows"]
            return {label: dict(windows=n, pool_share=n / pool, pool_percent=100 * n / pool)
                    for label, n in sorted(counts.items())}

        domain_totals = totals("domain")
        freq_totals = totals("frequency")
        expected_counts = (domain_totals["unknown"]["windows"], freq_totals["unknown"]["windows"],
                           domain_totals["retail"]["windows"], domain_totals["finance"]["windows"])
        if expected_counts != (7877, 1586, 1561, 622):
            raise ValueError(f"Frozen metadata count mismatch: {expected_counts}")
        summary = dict(
            total_windows=pool, target_coarse_domains=sorted(set(COARSE.values())),
            coarse_domain_totals=domain_totals, frequency_bin_totals=freq_totals,
            source_only_domains=["web"],
            unknown_exclusions={
                method: dict(**rollup["unknown"], subsets={
                    key: dict(windows=row["windows"], pool_share=row["windows"] / pool)
                    for key, row in source.items() if row[field] == "unknown"
                })
                for method, field, rollup in (
                    ("Meta-Domain", "domain", domain_totals),
                    ("Meta-Freq", "frequency", freq_totals))
            },
            insufficient_budget=dict(
                selection_count=contract["selection_count"],
                windows={label: domain_totals[label]["windows"] for label in ("retail", "finance")},
                policy="Retain every eligible window, train for 1000 steps with replacement, and log the number of unique windows.",
            ),
        )
        write_frozen(directory / "src_metadata_map.json", dict(
            source_manifest=str(manifest.relative_to(ROOT)), summary=summary,
            classification="User-confirmed subset metadata; mixed or unresolved values are unknown.",
            frequency_bins=["<1H", "1H", ">=1D"], subsets=source))
    logger.info("stage=summary tasks=%d groups=%d subsets=%d elapsed=%s output=%s",
                len(tasks), len({task["group"] for task in tasks.values()}), len(source),
                format_duration(time.monotonic() - began), directory)


if __name__ == "__main__":
    main()
