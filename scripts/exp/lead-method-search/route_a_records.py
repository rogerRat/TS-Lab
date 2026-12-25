"""Publish batch status to the existing experiment and global indexes."""

import csv
import json
from scripts.tools.experiment_docs import batch_docs, replace_section, update_indexes


EXPERIMENT = "lead-method-search"
TITLES = {
    "completed": "\u5df2\u5b8c\u6210",
    "queued": "\u6392\u961f",
    "awaiting": "\u5f85\u63d0\u4ea4",
    "started": "\u5df2\u5f00\u59cb",
    "failed": "\u4e2d\u65ad",
    "pending_result": "\u5f85\u4ea7\u51fa\u6c47\u603b",
    "no_result": "\u65e0\u7ed3\u679c",
}


def publish_progress(root):
    data = json.loads((root / "protocol.json").read_text())
    tasks = len(data["tasks"])
    base_path = "outputs/lead-method-search/route-a"
    preflight = root / "route-a-preflight/summary.json"
    launched = (root / "launch.json").is_file()
    failed = (root / "queue-failure.json").is_file()
    alpha = selected(root, "alpha")
    ratio = selected(root, "ratio")
    documents, index, completed = [], [], []
    diag = root / "route-a-diagnostics/.complete"
    documents.append((EXPERIMENT, "route-a-diagnostics", "CPU \u6c47\u603b\u5df2\u7b97\u68af\u5ea6\u4e0e\u5386\u53f2\u66dd\u5149",
                      "32 \u4efb\u52a1\uff0c\u524d\u7f6e\u8bca\u65ad",
                     TITLES["completed"] if diag.is_file() else TITLES["awaiting"],
                     "32/32" if diag.is_file() else TITLES["no_result"],
                     f"{base_path}/route-a-diagnostics/by_task.csv"))
    if preflight.is_file():
        result = json.loads(preflight.read_text())
        count = result["completed_cells"]
        value = f"{count} \u7ec4\u8bc4\u6d4b\uff0c\u6bcf\u6b21 {result['optimizer_steps']} \u6b65"
    else:
        value = TITLES["no_result"]
    documents.append((EXPERIMENT, "route-a-preflight", "\u771f\u5b9e GPU/MPS \u9884\u6f14",
                      "12 \u4e2a\u8bc4\u6d4b\u5355\u5143\uff0c\u6bcf\u6b21 32 \u6b65",
                     TITLES["completed"] if preflight.is_file() else TITLES["awaiting"],
                     value, f"{base_path}/route-a-preflight/summary.json" if preflight.is_file() else ""))
    for seed in (0, 1, 2):
        for name in data["planned_batches"]:
            dest = root / name / f"seed-{seed}"
            finished = sum(path.is_file() for path in dest.glob("runs/*/.complete"))
            summary = dest / "summary.json"
            path = f"{base_path}/{name}/seed-{seed}/"
            if summary.is_file() and (dest / ".complete").is_file():
                values = json.loads(summary.read_text())
                status = TITLES["completed"]
                result = (f"{tasks}/{tasks}, MASE {values['relative_mase']:+.3%}, "
                          f"WQL {values['relative_wql']:+.3%}")
            else:
                status = TITLES["failed" if failed and dest.exists() else "started" if dest.exists()
                                else "queued" if launched else "awaiting"]
                result = f"{finished}/{tasks}, " + TITLES[
                    "pending_result" if finished else "no_result"]
            config = describe(name, alpha, ratio)
            batch = f"{name}-seed-{seed}"
            artifact = path + "by_task.csv" if summary.is_file() else path if dest.is_dir() else ""
            work = f"32 \u4efb\u52a1\uff0c\u79cd\u5b50 {seed}" + ("\uff0c\u4e24\u6298\u72ec\u7acb\u5fae\u8c03" if name == "route-a-cross02" else "")
            documents.append((EXPERIMENT, batch, config, work, status, result, artifact))
            index.append(dict(batch=name, seed=seed, configuration=config, status=status,
                              complete_tasks=finished, total_tasks=tasks, output=path))
            if summary.is_file() and (dest / ".complete").is_file():
                with (dest / "by_task.csv").open() as stream:
                    for scores in csv.DictReader(stream):
                        completed.append(dict(batch=name, seed=seed, alpha=values["alpha"],
                                              history_ratio=values["ratio"], **scores))
        if ratio is not None:
            compare_control(root, seed, ratio)
    write_csv(root / "batch_index.csv", index)
    if completed:
        write_csv(root / "results_available.csv", completed)
    for experiment, batch, _, _, status, result, _ in documents[2:]:
        replace_section(batch_docs(experiment, batch) / "results.md",
                        "BATCH OBSERVATION", f"{status}\u3002{result}\u3002")
    update_indexes(documents)


def compare_control(root, seed, ratio):
    selected = root / f"route-a-mix{ratio:02d}-hist" / f"seed-{seed}"
    random = root / "route-a-mix-rand10" / f"seed-{seed}"
    if not all((dest / ".complete").is_file() for dest in (selected, random)):
        return
    with (random / "by_task.csv").open() as stream:
        controls = {row["task"]: row for row in csv.DictReader(stream)}
    comparison = []
    with (selected / "by_task.csv").open() as stream:
        for row in csv.DictReader(stream):
            record = dict(task=row["task"], seed=seed)
            for metric in ("mase", "wql"):
                score = float(row[metric])
                control = float(controls[row["task"]][metric])
                record.update({metric: score, f"random_{metric}": control,
                               f"relative_{metric}": score / control - 1 if control else None})
            comparison.append(record)
    write_csv(random / "selected_vs_random.csv", comparison)


def write_csv(path, rows):
    temporary = path.with_suffix(".partial")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def selected(root, key):
    path = root / f"chosen-{key}.json"
    return json.loads(path.read_text())[key] if path.is_file() else None


def describe(name, alpha, ratio):
    if name == "route-a-mix-rand10":
        return f"random 10%, p_ref={ratio}%" if ratio else "random 10%, p_ref=p*"
    if "-mix" in name:
        share = int(name.removeprefix("route-a-mix").split("-")[0])
        return f"alpha={alpha or 'alpha*'}, p_ref={share}%"
    if "-expert-" in name:
        return f"alpha={alpha or 'alpha*'}, {name.rsplit('-', 1)[-1]}, RR + refT"
    if "-alpha" in name:
        selection = int(name.removeprefix("route-a-alpha").split("-")[0])
        method = "refT + hist-slct (RR)" if name.endswith("union") else "hist-slct (RR)"
        return f"alpha={selection}%, {method}"
    return "2%, signed RR, A/B"

