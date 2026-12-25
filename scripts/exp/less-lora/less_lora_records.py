"""Refresh the experiment's batch documents and shared index sections."""
from datetime import datetime
import fcntl
from itertools import product
from pathlib import Path
from zoneinfo import ZoneInfo

from core import ABLATIONS, BASELINES, DIAGNOSES, MATRIX, OUT, ROOT, SEEDS, TASKS, json

TEXT = {"title":"Chronos-2 LoRA \u68af\u5ea6\u9009\u6570\u4e0e\u673a\u7406\u8bca\u65ad","design":"\u6279\u6b21\u8bbe\u8ba1","result":"\u5b9e\u9645\u7ed3\u679c","config":"\u6267\u884c\u53e3\u5f84","time":"\u6587\u6863\u751f\u6210\u65f6\u95f4","state":"\u72b6\u6001","use":"\u5de5\u4f5c\u5185\u5bb9","no":"\u6682\u65e0\u6b63\u5f0f\u7ed3\u679c\u3002","complete":"\u5df2\u5b8c\u6210","running":"\u6267\u884c\u4e2d","ready":"\u5df2\u6392\u961f","planned":"\u5f85\u63d0\u4ea4","failed":"\u672a\u901a\u8fc7\u6216\u5931\u8d25","waiting":"\u7b49\u5f85\u6821\u51c6\u6216\u524d\u7f6e\u6279\u6b21","root":"\u539f\u59cb\u4ea7\u7269","detail":"\u5b8c\u6574\u8bbe\u8ba1\u4e0e\u53c2\u6570","experiment":"\u5b9e\u9a8c\u4ee3\u53f7","update":"\u6700\u540e\u8bb0\u5f55\u65f6\u95f4","actual":"\u5b9e\u9645\u542f\u52a8\u65f6\u95f4","unknown":"\u5f85\u8fd0\u884c\u8bb0\u5f55","linked":"\u8fd0\u884c\u5165\u53e3","index":"\u6279\u6b21\u5b8c\u6574\u4ee3\u53f7","outcome":"\u6307\u6807\u53ca\u539f\u59cb\u4ea7\u7269","setup":"\u672c\u6279\u6b21\u4f7f\u7528\u5171\u4eab\u51bb\u7ed3\u6a21\u578b\u3001\u6570\u636e\u3001\u4f18\u5316\u4e0e\u6307\u6807\u5b9a\u4e49\u3002\u53c2\u6570\u548c\u5b9e\u73b0\u7ec6\u8282\u89c1\u5b8c\u6574\u6267\u884c\u65b9\u6848\u3002","task":"\u4efb\u52a1","seed":"\u79cd\u5b50","cell":"\u5df2\u9a8c\u8bc1\u5355\u5143\u6570","stage1":"\u516d\u4e2a\u57fa\u7ebf\u3001\u56db\u7ef4\u56e0\u5b50\u77e9\u9635\u548c\u5355\u68c0\u67e5\u70b9\u6d88\u878d","stage2":"\u7eaf\u5916\u90e8 rr-cos \u7b49\u5bb9\u91cf\u8bca\u65ad","early":"LoRA \u79e9\u4e0e\u5b66\u4e60\u7387\u6807\u5b9a","warm":"\u901a\u7528\u6c60\u70ed\u8eab\u4e0e\u76f8\u90bb\u68c0\u67e5\u70b9\u540c\u7a97\u81ea\u4f59\u5f26","cache":"\u53cc\u68c0\u67e5\u70b9\u5019\u9009\u4e0e\u53c2\u8003\u7684 Adam \u66f4\u65b0\u6295\u5f71\u7f13\u5b58","audit":"\u4efb\u52a1\u5185\u3001\u5386\u53f2\u5230\u6d4b\u8bd5\u53ca\u5143\u6570\u636e\u9886\u57df\u68af\u5ea6\u5ba1\u8ba1","pilot":"\u7f29\u5c0f\u89c4\u6a21 TIME/FEV \u7aef\u5230\u7aef\u8bd5\u8dd1","exact":"\u6b63\u5f0f\u9884\u7b97\u548c\u6b65\u6570\u7684\u5355\u5143\u8bd5\u8dd1","chronology":"\u542f\u52a8\u987a\u5e8f\u4e0e\u6279\u6b21\u7d22\u5f15"}
DOC = ROOT / "docs"
EXPERIMENT = DOC / "exp/less-lora"
PRECHECKS = {
    "s00-lora-calib": ("early", "grid.json"),
    "formal-pilot": ("pilot", "status.json"),
    "s00-warmup-selfcos": ("warm", "selfcos.json"),
    "s01-grad-cache": ("cache", "ckpt-500/manifest.json"),
    "s01-grad-audit": ("audit", "ckpt-500.json"),
    "formal-scale-pilot": ("exact", "summary.json"),
}


def load(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def write(path, contents):
    if path.is_file() and path.read_text() == contents:
        return
    temp = path.with_name(path.name + ".less-lora-partial")
    temp.write_text(contents, encoding="utf-8")
    temp.replace(path)


def rel(path):
    return "outputs/less-lora/" + path.relative_to(OUT).as_posix()


def state(batch, marker, phase, started, status, launch):
    if marker.is_file():
        return "complete"
    if batch == "s00-lora-calib" and load(OUT / batch / "grid.json").get("passed") is False:
        return "failed"
    if status.get("stage") == phase:
        return "failed" if status["state"] == "failed" else "running"
    if started:
        return "running"
    return "ready" if launch else "planned"


def build_rows():
    status = load(OUT / "status.json")
    launch = (OUT / "submitted.json").is_file()
    active_seed = load(OUT / "seed-progress/current.json").get("seed")
    for batch, (label, data) in PRECHECKS.items():
        path = OUT / batch
        evidence = path / data
        marker = path / (".audit-complete" if label == "warm" else ".complete")
        started = next(iter(path.glob("*/??/*/contract.json")), None) if label == "early" else None
        phase = batch if label != "exact" else "formal-scale-pilot"
        result = TEXT["no"]
        if label == "early":
            grid = load(evidence)
            if grid:
                winner = grid["grid"][0]
                result = (f"r={winner['rank']}, lr={winner['learning_rate']:.2g}, "
                          f"LoRA/full={winner['geometric_ratio']:.5f}")
        elif label == "pilot":
            trial = load(evidence)
            if trial.get("state") == "complete":
                result = f"30/30, {trial['elapsed_seconds']:.1f} s"
            elif trial.get("state") == "failed":
                result = trial["stage"]
        elif label == "warm" and evidence.is_file():
            records = load(evidence)["comparisons"]
            result = ", ".join(f"{key} cosine={value['median']:.4f}" for key, value in records.items())
        elif marker.is_file() and label == "cache":
            result = f"{load(evidence)['total_windows']:,} windows/ckpt"
        elif marker.is_file() and label == "audit":
            result = f"{len(load(evidence)['tasks'])} tasks/ckpt"
        elif marker.is_file() and label == "exact":
            result = f"{load(evidence)['cells']}/6"
        yield batch, TEXT[label], state(batch, marker, phase, started, status, launch), result, rel(evidence), path
    for arm, seed in product((*BASELINES, *MATRIX, *ABLATIONS, *DIAGNOSES), SEEDS):
        batch = f"{arm}-seed-{seed}"
        path = OUT / batch
        phase = "stage1" if arm.startswith("s1-") else "stage2"
        records = [load(path / code / "metrics.json") for code in TASKS
                   if (path / code / ".complete").is_file()]
        result = f"{len(records)}/{len(TASKS)}" if records else TEXT["no"]
        if records:
            labels = ("tst-same-fold", "tst-cross-fold") if arm == "s2-ab-signed" else (
                ("tst-abs",) if arm == "s2-ab-abs" else (None,))
            for label in labels:
                metrics = [r[label] if label else r for r in records]
                avg = {key: sum(r[key] for r in metrics) / len(metrics) for key in ("mase", "wql")}
                prefix = f"{label} " if label else ""
                result += f" / {prefix}MASE={avg['mase']:.5f}, WQL={avg['wql']:.5f}"
        description = f"{TEXT[phase]} / {arm} / {TEXT['seed']} {seed}"
        batch_status = status
        if status.get("stage") == "seed-order" and seed == active_seed:
            batch_status = dict(status, stage=phase)
        yield batch, description, state(batch, path / ".complete", phase, bool(records), batch_status, launch), result, rel(path), path


def stamp(path):
    if not path.exists():
        return TEXT["unknown"]
    return datetime.fromtimestamp(path.stat().st_ctime, ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def refresh():
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".records.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = list(build_rows())
        progress, results, chronological = [], [], []
        for batch, work, status, result, evidence, path in rows:
            state_label = TEXT[status]
            directory = EXPERIMENT / batch
            directory.mkdir(exist_ok=True)
            code = f"less-lora/{batch}"
            original = directory / "exp.md"
            recorded = original.read_text().splitlines() if original.exists() else []
            prefix = TEXT["time"] + " "
            created = next((line[len(prefix):].rstrip() for line in recorded if line.startswith(prefix)),
                           stamp(directory))
            started = stamp(path)
            write(original, f"# {code}\n\n"
                  f"| {TEXT['config']} | {TEXT['use']} | {TEXT['state']} |\n| --- | --- | --- |\n"
                  f"| `{batch}` | {work} | {state_label} |\n\n"
                  f"{TEXT['time']} {created}  \n{TEXT['actual']} {started}\n\n"
                  f"{TEXT['setup']} [{TEXT['detail']}](../README.md)\n\n"
                  f"{TEXT['root']} `{evidence}`\n")
            write(directory / "results.md", f"# {code} {TEXT['result']}\n\n"
                  f"| {TEXT['state']} | {TEXT['result']} | {TEXT['root']} |\n| --- | --- | --- |\n"
                  f"| {state_label} | {result} | `{evidence}` |\n\n"
                  f"[{TEXT['detail']}](../README.md)\n")
            progress.append(f"| `{code}` | {work} | {state_label} | {result} | ["
                            f"{TEXT['design']}](exp/{code}/exp.md) |")
            results.append(f"| `{code}` | {work} | {state_label} | {result} | ["
                           f"{TEXT['result']}](exp/{code}/results.md) / `{evidence}` |")
            chronological.append((started if path.exists() else "~", batch, state_label))
        header = f"| {TEXT['index']} | {TEXT['use']} | {TEXT['state']} | {TEXT['result']} | {TEXT['root']} |"
        for fname, items in (("EXP.md", progress), ("RESULTS.md", results)):
            path = DOC / fname
            content = path.read_text()
            opening = "<!-- less-lora:begin -->"
            closing = "<!-- less-lora:end -->"
            block = "\n".join((opening, f"## [{TEXT['title']}](exp/less-lora/README.md)",
                               "", header, "| --- | --- | --- | --- | --- |", *items, closing))
            if opening in content:
                left, rest = content.split(opening, 1)
                _, right = rest.split(closing, 1)
                content = left + block + right
            else:
                content = content.rstrip() + "\n\n" + block + "\n"
            write(path, content)
        lines = [f"# {TEXT['chronology']}", "",
                 f"| {TEXT['actual']} | {TEXT['index']} | {TEXT['state']} |", "| --- | --- | --- |"]
        dated = sorted(chronological, key=lambda row: row[0])
        for started, batch, status in dated:
            time = started if started != "~" else TEXT["unknown"]
            lines.append(f"| {time} | [`less-lora/{batch}`]({batch}/exp.md) | {status} |")
        write(EXPERIMENT / "timeline.md", "\n".join(lines) + "\n")


if __name__ == "__main__":
    refresh()

