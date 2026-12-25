"""Publish the ablation comparison table from completed artifacts."""
import json
from pathlib import Path


def body(root):
    yield "# Adam moment ablation"
    geometry=root/"geometry-summary.json"
    if geometry.is_file():
        data=json.loads(geometry.read_text())
        yield ""
        yield "## Mean cosine across task centroids"
        yield ""
        yield "v-only uses the per-window updated, bias-corrected second moment."
        yield ""
        yield "| Checkpoint | Reference | Aggregation | Raw | v-only | Adam | m component |"
        yield "| --- | --- | --- | ---: | ---: | ---: | ---: |"
        for checkpoint,scopes in data.items():
            for reference,labels in scopes.items():
                for mode in ("raw-mean","unit-window-mean"):
                    values=[labels[label][mode]["summary"]["mean"]
                            for label in ("raw","v-only","adam","m-component")]
                    scalars=" | ".join(f"{value:.5f}" for value in values)
                    yield f"| {checkpoint} | {reference} | {mode} | {scalars} |"
    yield ""
    yield "## Cross-task overlap of actual selections"
    yield ""
    yield "Single checkpoint 100. The overlap denominator is the selection budget."
    yield ""
    yield "| Comparison | Linear-Cos mean | Linear-Cos in all tasks | RR-Cos mean | RR-Cos in all tasks |"
    yield "| --- | ---: | ---: | ---: | ---: |"
    for key in ("a-adam-raw","b-v-only","c-raw-raw"):
        path=root/"selections"/key/"overlap.json"
        if not path.is_file():
            yield f"| {key} | pending | pending | pending | pending |"
            continue
        data=json.loads(path.read_text())
        result=[]
        for method in ("linear","rr"):
            result.extend((f"{data[method]['pairwise_overlap_fraction']['mean']:.2%}",
                           f"{data[method]['shared_by_all_tasks']:,}"))
        yield "| "+" | ".join((key,*result))+" |"


def publish_table(root):
    path=root/"comparison.md"
    pending=path.with_suffix(".partial")
    pending.write_text("\n".join(body(root))+"\n",encoding="utf-8")
    pending.replace(path)

