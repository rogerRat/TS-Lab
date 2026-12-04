import argparse
import logging
import os
import re
import threading
import time
from pathlib import Path

from modelscope.hub.api import HubApi

REPO_ID = "longRat/tslab-archive-20261129"
ROOT = Path("/root/TS-Lab")
SOURCE = ROOT / "archive"
STAGE = ROOT / "outputs/modelscope_archive_20261129"
TOKEN_FILE = ROOT / "ms_token.txt"
LOG_FILE = ROOT / "logs/modelscope-archive-20261129.log"
ALLOWED = {".csv", ".json", ".md", ".png", ".svg", ".npy", ".npz", ".txt"}


def category(name):
    if name.startswith(("v0-timer", "v0-chronostiny", "v0-chronos")):
        return "timerxl-and-cross-model"
    if name.startswith(("v0-active-value", "v0-gradient-proxy", "v0-var-proxy")):
        return "proxies-and-ranking"
    if name.startswith(("v0-grad", "v0-gradient-variance", "v0-directional")):
        return "gradient-geometry"
    if name.startswith("v0-crb-mech"):
        return "synthetic-mechanisms"
    return "anchor-reconstruction"


def get_logger():
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("upload_modelscope_archive")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s-[upload_modelscope_archive]-[%(stage)s]-%(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(LOG_FILE)
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


def report_path(name):
    return STAGE / "reports" / category(name.removesuffix(".md")) / name


def result_path(relative):
    return STAGE / "results" / category(relative.parts[0]) / relative


def prepare(logger):
    start = time.monotonic()
    source_root = SOURCE / "outputs/train"
    count = 0
    bytes_total = 0
    for source in source_root.rglob("*"):
        if not source.is_file() or not source.exists():
            continue
        relative = source.relative_to(source_root)
        if any(part in {"grad_cache", "gradients"} for part in relative.parts):
            continue
        if source.name in {"matched_gradients.npz", "selected_gradients.npz", "sample_head.npz", "sample_lora.npz"}:
            continue
        if not (source.suffix in ALLOWED or source.name.endswith(".csv.gz") or source.name in {".complete", ".analysis_complete"}):
            continue
        destination = result_path(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        source_real = source.resolve()
        if destination.exists():
            if not os.path.samefile(source_real, destination):
                raise RuntimeError(f"Staging conflict: {destination}")
        else:
            os.link(source_real, destination)
        count += 1
        bytes_total += source_real.stat().st_size
    extra_root = SOURCE / "v0-grad-mech-test/outputs/train"
    for source in extra_root.rglob("*"):
        if not source.is_file():
            continue
        relative = source.relative_to(extra_root)
        if any(part in {"grad_cache", "gradients"} for part in relative.parts):
            continue
        if not (source.suffix in ALLOWED or source.name.endswith(".csv.gz") or source.name == ".complete"):
            continue
        destination = result_path(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            os.link(source, destination)
        count += 1
        bytes_total += source.stat().st_size
    extra_results = SOURCE / "v0-grad-mech-test/results"
    for source in extra_results.glob("*"):
        if not source.is_file():
            continue
        destination = STAGE / "results/gradient-geometry/v0-grad-mech-test" / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            os.link(source, destination)
        count += 1
        bytes_total += source.stat().st_size
    reports = SOURCE / "v0-consolidated-20261112/source-and-report-snapshot/docs/results"
    report_count = 0
    for source in reports.glob("*.md"):
        destination = report_path(source.name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            os.link(source, destination)
        report_count += 1
    readme = (SOURCE / "README.md").read_text()
    readme = readme.replace("v0-grad-mech-test/outputs/train/v0-grad-mech-l2-norm/", "results/gradient-geometry/v0-grad-mech-l2-norm/")
    readme = re.sub(
        r"outputs/train/([^/]+)/([^)]*)",
        lambda match: f"results/{category(match.group(1))}/{match.group(1)}/{match.group(2)}",
        readme,
    )
    readme = re.sub(
        r"v0-consolidated-20261112/source-and-report-snapshot/docs/results/([^)]*\.md)",
        lambda match: f"reports/{category(Path(match.group(1)).stem)}/{match.group(1)}",
        readme,
    )
    (STAGE / "README.md").write_text(readme)
    logger.info("files=%d reports=%d bytes=%d stage=%s", count, report_count, bytes_total, STAGE, extra={"stage": "prepare-end"})
    logger.info("elapsed=%.1fs", time.monotonic() - start, extra={"stage": "prepare-end"})
    return sum(1 for item in STAGE.rglob("*") if item.is_file())


def verify_links():
    text = (STAGE / "README.md").read_text()
    for link in re.findall(r"\]\(([^)]+)\)", text):
        if not (STAGE / link).is_file():
            raise RuntimeError(f"Broken README link: {link}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    logger = get_logger()
    start = time.monotonic()
    logger.info("repo=%s source=%s stage=%s visibility=private endpoint=modelscope.ai", REPO_ID, SOURCE, STAGE, extra={"stage": "start"})
    expected = prepare(logger)
    verify_links()
    logger.info("README links checked; expected files=%d", expected, extra={"stage": "validate"})
    if args.prepare_only:
        return
    token = TOKEN_FILE.read_text().strip()
    if not token:
        raise RuntimeError("ModelScope token file is empty")
    api = HubApi(endpoint="https://www.modelscope.ai", token=token)
    if not api.repo_exists(REPO_ID, repo_type="dataset", token=token):
        api.create_repo(REPO_ID, repo_type="dataset", visibility="private", token=token)
    logger.info("repository ready", extra={"stage": "upload-start"})
    alive = threading.Event()
    def heartbeat():
        while not alive.wait(30):
            logger.info("upload active; elapsed=%.1fmin", (time.monotonic()-start)/60, extra={"stage": "heartbeat"})
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    def progress(event):
        logger.info("event=%s batches=%s/%s committed=%s/%s bytes=%s/%s elapsed=%.1fs", event.get("event"), event.get("batch_index"), event.get("num_batches"), event.get("committed_files"), event.get("total_files"), event.get("committed_bytes"), event.get("total_bytes"), event.get("elapsed", 0), extra={"stage": "upload-progress"})
    try:
        api.upload_folder(
            repo_id=REPO_ID,
            folder_path=str(STAGE),
            repo_type="dataset",
            commit_message="Archive classified experiment results",
            max_workers=4,
            use_cache=True,
            tracker_path=str(ROOT / "outputs/modelscope_archive_20261129_tracker"),
            progress_callback=progress,
        )
    finally:
        alive.set()
        thread.join(timeout=1)
    remote_count = 0
    for page in range(1, 4):
        files = api.get_dataset_files(REPO_ID, recursive=True, page_number=page, page_size=1000, token=token)
        remote_count += len(files)
        if len(files) < 1000:
            break
    if remote_count < expected:
        raise RuntimeError(f"Remote file count {remote_count} is below expected {expected}")
    logger.info("remote files=%d expected=%d", remote_count, expected, extra={"stage": "verify"})
    (STAGE / ".complete").write_text("complete\n")
    logger.info("elapsed=%.1fmin output=%s", (time.monotonic()-start)/60, STAGE, extra={"stage": "end"})


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.getLogger("upload_modelscope_archive").exception("upload failed", extra={"stage": "failure"})
        raise
