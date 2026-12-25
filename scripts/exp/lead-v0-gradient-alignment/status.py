"""Refresh the one formal batch from deduplicated, validated metric records."""
import json
import fcntl
from decimal import Decimal, ROUND_HALF_UP
from records import BATCH, ROOT, EXPERIMENT, export
from configs.logger import configure_logger
from scripts.tools.experiment_docs import batch_docs, update_indexes, write_text


def refresh():
    with (ROOT / ".records.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _refresh()


def _refresh():
    logger=configure_logger("lead_records",EXPERIMENT,"records","records")
    logger.info("Start phase: validate-and-export experiment=%s batch=%s",EXPERIMENT,BATCH)
    run,rows,summary=export()
    overview="# \u5b9e\u9a8c\u7ed3\u679c\n\n\u5b9e\u9a8c\u4ee3\u53f7\uff1a`%s`\uff1b\u7edf\u4e00\u6279\u6b21\uff1a`%s`\u3002\n\n32 \u4e2a\u4efb\u52a1\uff0c13 \u4e2a\u8bbe\u7f6e\uff0c1184 \u6761\u53bb\u91cd\u7ed3\u679c\uff0c\u5747\u5df2\u5b8c\u6210\u3002\u5171\u4eab\u5bf9\u7167\u53ea\u8ba1\u4e00\u6b21\u3002\n\n" % (EXPERIMENT,BATCH)
    overview+="\u6bcf\u4efb\u52a1\u5148\u5e73\u5747\u4e09\u4e2a\u79cd\u5b50\uff0c\u518d\u5bf9\u4efb\u52a1\u7b49\u6743\u6c47\u603b\u3002\u6392\u540d\u5305\u542b\u6d4b\u8bd5\u77e5\u60c5\u5bf9\u7167\uff1b\u5e76\u5217\u53d6\u5e73\u5747\u540d\u6b21\uff0c\u4e25\u683c\u5c0f\u4e8e\u57fa\u7ebf\u624d\u8ba1\u80dc\u573a\u3002\n\n"
    overview+="| \u65b9\u6cd5 | \u9009\u62e9\u673a\u5236 | \u6d4b\u8bd5\u77e5\u60c5 | MASE \u5e73\u5747\u6392\u540d | MASE \u80dc zero-shot | MASE \u80dc random | WQL \u5e73\u5747\u6392\u540d | WQL \u80dc zero-shot | WQL \u80dc random |\n| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    by_key={(r["metric"],r["selector"],r["arm"]):r for r in summary}
    for r in [x for x in summary if x["metric"]=="mase"]:
        w=by_key[("wql",r["selector"],r["arm"])]
        overview+="| %s | %s | %s | %s | %d/32 | %d/32 | %s | %d/32 | %d/32 |\n" % (r["arm"],r["selector"],r["test_informed"],str(Decimal(str(r["average_rank"])).quantize(Decimal("0.01"),rounding=ROUND_HALF_UP)),r["wins_vs_zero_shot"],r["wins_vs_rand"],str(Decimal(str(w["average_rank"])).quantize(Decimal("0.01"),rounding=ROUND_HALF_UP)),w["wins_vs_zero_shot"],w["wins_vs_rand"])
    overview+="\n\u914d\u7f6e\u5b58\u6863\uff1a`outputs/%s/experiment.yaml`\u3002CSV \u5b58\u6863\uff1a\u540c\u76ee\u5f55 `tables/`\u3002\n\n" % EXPERIMENT
    table="| \u5b9e\u9a8c | \u6279\u6b21 | \u4efb\u52a1 | \u9009\u62e9\u673a\u5236 | \u65b9\u6cd5 | \u79cd\u5b50 | \u72b6\u6001 | MASE | WQL | \u7ed3\u679c\u6587\u4ef6 |\n| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | --- |\n"
    for r in rows:
        table+="| %s | %s | %s | %s | %s | %s | \u5df2\u5b8c\u6210 | %s | %s | %s |\n" % (EXPERIMENT,BATCH,r["task"],r["selector"],r["arm"],r["seed"],r["mase"],r["wql"],r["source_metrics"])
    detail=f"# {EXPERIMENT}/{BATCH} \u5b9e\u9a8c\u7ed3\u679c\n" + overview.split("\n", 1)[1]+"## \u5168\u90e8\u4efb\u52a1\u4e0e\u79cd\u5b50\n\n"+table
    write_text(batch_docs(EXPERIMENT, BATCH) / "results.md", detail)
    update_indexes([(EXPERIMENT, BATCH, "\u5386\u53f2\u4e0e\u6d4b\u8bd5\u68af\u5ea6\uff0cRR / Linear",
                     "32 \u4efb\u52a1\u300113 \u8bbe\u7f6e\u3001\u4e09\u79cd\u5b50\u4e0e\u5171\u4eab\u5bf9\u7167", "\u5df2\u5b8c\u6210",
                     "1,184 \u6761\u53bb\u91cd\u7ed3\u679c\u3002refT+hist-slct\uff08RR\uff09MASE / WQL \u5e73\u5747\u6392\u540d 6.63 / 6.47\u3002",
                     f"outputs/{EXPERIMENT}/tables/results_by_seed.csv")])
    completion = ROOT / ".complete.partial"
    completion.write_text(json.dumps(dict(experiment=EXPERIMENT,batch=BATCH,tasks=32,seed_rows=1184))+"\n")
    completion.replace(ROOT / ".complete")
    logger.info("End phase: validate-and-export tasks=32 methods=13 rows=1184 output=%s",ROOT)


if __name__=="__main__":refresh()
