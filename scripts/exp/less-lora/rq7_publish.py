"""Render measured RQ7 tables and update the experiment indices."""
from collections import defaultdict
from statistics import mean

from core import ROOT, json, format_duration

DOC = ROOT/"docs/exp/less-lora-v0/less_lora_v0.md"
BATCH = "less-lora-v0-sgd-sgd/rq7-mechanism"
BEGIN = "<!-- rq7-results:begin -->"
END = "<!-- rq7-results:end -->"


def replace(path, text):
    partial = path.with_suffix(".rq7.partial")
    partial.write_text(text)
    partial.replace(path)


def table(head, rows):
    return "\n".join(["| "+" | ".join(map(str,head))+" |","| "+" | ".join(["---"]*len(head))+" |",
                      *("| "+" | ".join(map(str,row))+" |" for row in rows)])


def index(state, value):
    for name in ("EXP","RESULTS"):
        page = ROOT/"docs"/f"{name}.md"
        lines = page.read_text().splitlines()
        for i, line in enumerate(lines):
            if line.startswith(f"| [`{BATCH}`]"):
                fields = line.split("|")
                fields[4:6] = [f" {state} ",f" {value} "]
                lines[i] = "|".join(fields)
                break
        else:
            raise ValueError(f"Missing RQ7 entry in {page}")
        replace(page,"\n".join(lines)+"\n")


def publish(dest, elapsed):
    static, drift, warm = [json.loads((dest/f"{name}.json").read_text())
                           for name in ("static","drift","warmup")]
    grouped = defaultdict(list)
    for row in static:
        grouped[row["point"],row["method"]].append(row)
    metrics = ("to_history","to_test","norm_retention")
    centers = {key:[mean(row[m] for row in rows) for m in metrics] for key,rows in grouped.items()}
    parts = ["#### \u8bca\u65ad\u4e00\uff1a\u9759\u6001\u9009\u96c6\u5bf9\u9f50", "",
             table(("\u68c0\u67e5\u70b9","\u65b9\u6cd5","\u5bf9\u5386\u53f2\u4f59\u5f26","\u5bf9 Test \u4f59\u5f26","\u8303\u6570\u4fdd\u7559\u7387"),
                   [(p,m,*[f"{v:.4f}" for v in vals]) for (p,m),vals in sorted(centers.items())])]
    top = {p:max((centers[p,m][1],m) for q,m in centers if q==p and m.startswith("hist")) for p in (100,500)}
    claim1 = "\u5386\u53f2\u9009\u6cd5\u4e2d\uff0c\u5bf9 Test \u5e73\u5747\u4f59\u5f26\u6700\u9ad8\u8005\u5728 ckpt-100 \u4e3a " + (
        f"`{top[100][1]}`\uff08{top[100][0]:.3f}\uff09\uff0c\u5728 ckpt-500 \u4e3a `{top[500][1]}`\uff08{top[500][0]:.3f}\uff09\u3002"
        f"\u540c\u68c0\u67e5\u70b9\u968f\u673a\u7ec4\u4e3a {centers[100,'random'][1]:.3f} \u548c {centers[500,'random'][1]:.3f}\u3002")
    parts += ["",claim1,"","#### \u8bca\u65ad\u4e8c\uff1a\u4e0b\u6e38\u68af\u5ea6\u6f02\u79fb",""]
    groups = defaultdict(list)
    for row in drift:
        groups[row["arm"],row["step"]].append(row)
    assert all(len(x)==4 for x in groups.values())
    curves = {k:[mean(row[m] for row in rows) for m in ("to_100","to_500","history_to_test")]
              for k,rows in groups.items()}
    parts += [table(("\u8bad\u7ec3\u7ec4","\u6b65\u6570","\u5386\u53f2\u5bf9 ckpt-100","\u5386\u53f2\u5bf9 ckpt-500","\u5386\u53f2\u5bf9\u5f53\u524d Test"),
                    [(a,t,*[f"{v:.4f}" for v in values]) for (a,t),values in sorted(curves.items())])]
    arm = "union-hist-block-cos-b32"
    claim2 = (f"B=32 \u8054\u5408\u7ec4\u7684\u5386\u53f2\u5230 ckpt-100 \u65b9\u5411\u4f59\u5f26\uff0c\u4ece\u7b2c 0 \u6b65\u7684 {curves[arm,0][0]:.3f} "
              f"\u53d8\u4e3a\u7b2c 1,000 \u6b65\u7684 {curves[arm,1000][0]:.3f}\u3002\u5b8c\u6574\u8f68\u8ff9\u89c1\u7b2c 8.4 \u8282\u3002")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(12,3.2),layout="constrained")
    for j, label in enumerate(("History vs ckpt-100","History vs ckpt-500","History vs current test")):
        for name in sorted({a for a,t in curves}):
            steps = sorted(t for a,t in curves if a==name)
            axes[j].plot(steps,[curves[name,t][j] for t in steps],marker="o",label=name)
        axes[j].set(xlabel="Training step",ylabel="Mean cosine",title=label)
    axes[-1].legend(fontsize=6)
    fig.savefig(dest/"drift.png",dpi=150)
    plt.close(fig)
    parts += ["",claim2,"","\u66f2\u7ebf\u89c1 `outputs/less-lora-v0-sgd-sgd/followups/rq7-mechanism/drift.png`\u3002",
              "","#### \u8bca\u65ad\u4e09\uff1a\u70ed\u8eab\u540c\u7a97\u68af\u5ea6\u504f\u8f6c",""]
    by_pair = {(r["cohort"],r["left"],r["right"]):r for r in warm}
    claim3 = (f"\u5019\u9009\u7a97 ckpt-100 \u5230 ckpt-500 \u7684\u5e73\u5747\u4f59\u5f26\u4e3a {by_pair['source',100,500]['mean']:.3f}\uff0c"
              f"\u53cd\u5411\u5360\u6bd4\u4e3a {by_pair['source',100,500]['negative']:.1%}\u3002\u5230 ckpt-1000 \u7684\u5bf9\u5e94\u503c\u4e3a "
              f"{by_pair['source',100,1000]['mean']:.3f} \u548c {by_pair['source',100,1000]['negative']:.1%}\u3002")
    parts += [claim3,""]
    for cohort in ("source","hist","tst"):
        steps = list(range(0,1001,100))
        parts += [f"**{cohort} \u540c\u7a97\u4f59\u5f26\u5747\u503c\u77e9\u9635**","",table(("\u6b65\u6570",*steps),
            [(a,*["1.000" if a==b else f"{by_pair[cohort,min(a,b),max(a,b)]['mean']:.3f}" for b in steps]) for a in steps]),"",
            table(("\u5de6\u68c0\u67e5\u70b9","\u53f3\u68c0\u67e5\u70b9","\u6709\u6548\u7a97","\u5747\u503c","\u4e2d\u4f4d\u6570","\u6807\u51c6\u5dee","P05","P95","<0.2","<0"),
                  [(a,b,r["n"],*[f"{r[key]:.3f}" for key in ("mean","median","sd","p05","p95")],
                    f"{r['below_02']:.1%}",f"{r['negative']:.1%}")
                   for (group,a,b),r in by_pair.items() if group==cohort and (b-a==100 or a in (0,100,500) or b==500)]),""]
    durations = defaultdict(float)
    for path in (dest/"resources").glob("*.json"):
        record = json.loads(path.read_text())
        durations[record["phase"]] += record["elapsed_seconds"]
    parts += ["#### \u5b9e\u6d4b\u8017\u65f6","",table(("\u9636\u6bb5","\u5899\u949f\u8017\u65f6"),
              [(name,format_duration(value)) for name,value in sorted(durations.items())]),"",
              "\u8fd9\u4e9b\u8bca\u65ad\u8861\u91cf\u65b9\u5411\u4e0e\u9009\u96c6\u7279\u5f81\u3002\u4e09\u9879\u7ed3\u679c\u5e94\u4e0e RQ6 \u7684\u9884\u6d4b\u6307\u6807\u914d\u5bf9\u89e3\u91ca\u3002",""]
    body = "\n".join(parts)
    replace(ROOT/"docs/exp"/BATCH/"results.md","# RQ7 \u673a\u5236\u8bca\u65ad\u7ed3\u679c\n\n"+body)
    manuscript = DOC.read_text()
    front, tail = manuscript.split(BEGIN)
    _, rear = tail.split(END)
    updated = front+BEGIN+"\n"+body+"\n"+END+rear
    for claim in (claim1,claim2,claim3):
        updated = updated.replace("| \u5f85\u5b9e\u6d4b\u3002 |",f"| {claim} |",1)
    replace(DOC,updated)
    index("\u5df2\u5b8c\u6210","\u4e09\u9879\u8bca\u65ad\u7684\u7edf\u8ba1\u8868\u53ca\u5b9e\u6d4b\u8017\u65f6\u5df2\u6c47\u603b")
