#!/usr/bin/env python3
# Purpose:
#   Upload/download Hugging Face Hub repos through the `hf` or `huggingface-cli` CLI.
#
# Dependencies:
#   pip install -U huggingface_hub
#
# Usage:
#   # Run these commands from the project root.
#   export HF_TOKEN=<your_access_token>
#
#   Upload:
#     python -m hub.hf upload /path/to/folder \
#       --namespace RogersPyke
#
#   By default the repository name is derived from the folder basename and the
#   repository is created as a dataset. Pass --repo-name and/or
#   --repo-type model to override those defaults.
#
#   Download:
#     python -m hub.hf download RogersPyke/my_dataset \
#       --repo-type dataset \
#       --local-dir ./my_dataset
#
#   Download specific files:
#     python -m hub.hf download RogersPyke/my_dataset \
#       --repo-type dataset \
#       --local-dir ./my_dataset \
#       --include "*.parquet" "*.json"
#
# Notes:
#   - Token priority: --token > HF_TOKEN > local hf login.
#   - For private repos, pass --token or run `hf auth login`.

from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, List, Optional, TypeVar

from configs.logger import configure_logger


import yaml
from configs.paths import CONFIGS, LOGS as LOG_DIR

CONFIG_PATH = CONFIGS / "hub" / "hf.yaml"


def load_hub_config(config_path: Path = CONFIG_PATH) -> dict:
    if not config_path.is_file():
        return {}
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Hub config must be a YAML mapping: {config_path}")
    return loaded


def normalize_endpoint(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    raw = str(value).strip().rstrip("/")
    if not raw:
        return None
    if raw.lower().startswith(("http://", "https://")):
        return raw
    return f"https://{raw}"


def resolve_endpoint(cli_endpoint: Optional[str], config: Optional[dict] = None) -> Optional[str]:
    cfg = config if config is not None else load_hub_config()
    return normalize_endpoint(cli_endpoint if cli_endpoint is not None else cfg.get("endpoint"))


def resolve_namespace(cli_namespace: Optional[str], config: Optional[dict] = None) -> Optional[str]:
    cfg = config if config is not None else load_hub_config()
    candidate = cli_namespace if cli_namespace is not None else (cfg.get("namespace") or cfg.get("username"))
    if candidate is None:
        return None
    value = str(candidate).strip()
    return value or None


def resolve_token(cli_token: Optional[str], config: Optional[dict] = None) -> Optional[str]:
    cfg = config if config is not None else load_hub_config()
    candidate = cli_token if cli_token is not None else cfg.get("token")
    if candidate is None:
        return None
    value = str(candidate).strip()
    return value or None


def _utc8_now() -> datetime:
    return datetime.now(timezone(timedelta(hours=8)))


def _setup_logging(task: str = "hf") -> logging.Logger:
    return configure_logger("hub.hf", "hub", task, "HUB/HF")


def sanitize_repo_name(name: str) -> str:
    s = name.strip().strip("/")
    if not s:
        return "upload-repo"
    s = re.sub(r"[^a-zA-Z0-9._-]+", "-", s)
    s = re.sub(r"-{2,}", "-", s).strip("-._")
    return s or "upload-repo"


def find_hf_cli(logger: logging.Logger) -> Optional[str]:
    for cmd in ("hf", "huggingface-cli"):
        p = shutil.which(cmd)
        if p:
            logger.debug("Found CLI: %s", p)
            return p

    logger.error("'hf' or 'huggingface-cli' not found. Install: pip install -U huggingface_hub")
    return None


def _argv_for_log(argv: List[str]) -> str:
    out: List[str] = []
    skip_next = False

    for a in argv:
        if skip_next:
            out.append("<redacted>")
            skip_next = False
            continue

        if a in ("--token", "-t"):
            out.append(a)
            skip_next = True
        elif a.startswith("--token=") or a.startswith("-t="):
            out.append(a.split("=", 1)[0] + "=<redacted>")
        else:
            out.append(a)

    return " ".join(out)


_T = TypeVar("_T")


def _chunks(items: List[_T], size: int) -> Iterable[List[_T]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def run_cmd(
    logger: logging.Logger,
    argv: List[str],
    cwd: Optional[str] = None,
    env: Optional[dict] = None,
) -> None:
    logger.info("RUN: %s", _argv_for_log(argv))
    r = subprocess.run(argv, cwd=cwd, env=env)
    if r.returncode != 0:
        logger.error("Command failed, exit=%s", r.returncode)
        r.check_returncode()


def run_cmd_with_retry(
    logger: logging.Logger,
    argv: List[str],
    cwd: Optional[str] = None,
    *,
    env: Optional[dict] = None,
    max_retries: int = -1,
    retry_base_seconds: float = 5.0,
    retry_max_seconds: float = 300.0,
) -> None:
    failures = 0

    while True:
        try:
            run_cmd(logger, argv, cwd, env=env)
            return
        except subprocess.CalledProcessError:
            if max_retries >= 0 and failures >= max_retries:
                logger.error("Giving up after %s failed attempt(s)", failures + 1)
                raise

            delay = min(retry_base_seconds * (2**failures), retry_max_seconds)
            logger.warning(
                "Command failed, attempt=%s; retrying in %.1fs",
                failures + 1,
                delay,
            )
            time.sleep(delay)
            failures += 1


def add_token_args(argv: List[str], token: Optional[str]) -> List[str]:
    if token:
        return argv + ["--token", token]
    return argv


def make_repo_id(namespace: str, repo_name: str) -> str:
    ns = sanitize_repo_name(namespace)
    name = sanitize_repo_name(repo_name)
    return f"{ns}/{name}"


def _build_env(endpoint: Optional[str]) -> Optional[dict]:
    norm = normalize_endpoint(endpoint)
    if not norm:
        return None
    env = os.environ.copy()
    env["HF_ENDPOINT"] = norm
    return env


def ensure_repo_and_upload(
    *,
    cli: str,
    token: Optional[str],
    endpoint: Optional[str] = None,
    repo_id: str,
    folder: Path,
    repo_type: str,
    logger: logging.Logger,
    commit_message: Optional[str],
    batch_size: int,
    max_retries: int,
    retry_base_seconds: float,
    retry_max_seconds: float,
) -> None:
    create_argv = [
        cli,
        "repo",
        "create",
        repo_id,
        "--repo-type",
        repo_type,
        "--exist-ok",
    ]
    create_argv = add_token_args(create_argv, token)

    cmd_env = _build_env(endpoint)
    run_cmd_with_retry(
        logger,
        create_argv,
        env=cmd_env,
        max_retries=max_retries,
        retry_base_seconds=retry_base_seconds,
        retry_max_seconds=retry_max_seconds,
    )

    if batch_size <= 0:
        upload_argv = [
            cli,
            "upload",
            repo_id,
            str(folder.resolve()),
            ".",
            "--repo-type",
            repo_type,
        ]
        if commit_message:
            upload_argv.extend(["--commit-message", commit_message])
        upload_argv = add_token_args(upload_argv, token)

        run_cmd_with_retry(
            logger,
            upload_argv,
            env=cmd_env,
            max_retries=max_retries,
            retry_base_seconds=retry_base_seconds,
            retry_max_seconds=retry_max_seconds,
        )

        logger.info("Done: uploaded %s -> %s", folder, repo_id)
        return

    entries = sorted(folder.iterdir(), key=lambda p: p.name)

    if not entries:
        logger.warning("No top-level files or directories under %s; repo created only", folder)
        return

    total_batches = (len(entries) + batch_size - 1) // batch_size

    for batch_idx, batch in enumerate(_chunks(entries, batch_size), start=1):
        logger.info(
            "Upload batch %s/%s, item_count=%s",
            batch_idx,
            total_batches,
            len(batch),
        )

        for entry in batch:
            upload_argv = [
                cli,
                "upload",
                repo_id,
                str(entry.resolve()),
                entry.name,
                "--repo-type",
                repo_type,
            ]
            if commit_message:
                upload_argv.extend(["--commit-message", commit_message])
            upload_argv = add_token_args(upload_argv, token)

            run_cmd_with_retry(
                logger,
                upload_argv,
                env=cmd_env,
                max_retries=max_retries,
                retry_base_seconds=retry_base_seconds,
                retry_max_seconds=retry_max_seconds,
            )

    logger.info("Done: uploaded %s -> %s", folder, repo_id)


def download_repo(
    *,
    cli: str,
    token: Optional[str],
    endpoint: Optional[str] = None,
    repo_id: str,
    repo_type: str,
    local_dir: Optional[Path],
    revision: Optional[str],
    include: Optional[List[str]],
    exclude: Optional[List[str]],
    dry_run: bool,
    logger: logging.Logger,
    max_retries: int,
    retry_base_seconds: float,
    retry_max_seconds: float,
) -> None:
    argv = [
        cli,
        "download",
        repo_id,
        "--repo-type",
        repo_type,
    ]

    if local_dir is not None:
        local_dir.mkdir(parents=True, exist_ok=True)
        argv.extend(["--local-dir", str(local_dir.resolve())])

    if revision:
        argv.extend(["--revision", revision])

    if include:
        for pat in include:
            argv.extend(["--include", pat])

    if exclude:
        for pat in exclude:
            argv.extend(["--exclude", pat])

    if dry_run:
        argv.append("--dry-run")

    argv = add_token_args(argv, token)

    run_cmd_with_retry(
        logger,
        argv,
        env=_build_env(endpoint),
        max_retries=max_retries,
        retry_base_seconds=retry_base_seconds,
        retry_max_seconds=retry_max_seconds,
    )

    if local_dir:
        logger.info("Done: downloaded %s -> %s", repo_id, local_dir)
    else:
        logger.info("Done: downloaded %s to Hugging Face cache", repo_id)


def add_common_retry_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--max-retries",
        type=int,
        default=-1,
        help="Max retries per CLI failure (-1=until success, 0=fail fast).",
    )
    p.add_argument(
        "--retry-base-seconds",
        type=float,
        default=5.0,
        help="Initial retry backoff seconds. Default: 5.",
    )
    p.add_argument(
        "--retry-max-seconds",
        type=float,
        default=300.0,
        help="Max retry backoff seconds. Default: 300.",
    )


def parse_args(
    argv: Optional[List[str]] = None,
    config: Optional[dict] = None,
) -> argparse.Namespace:
    cfg = config if config is not None else load_hub_config()
    default_ns = resolve_namespace(None, cfg)
    default_ep = resolve_endpoint(None, cfg)

    p = argparse.ArgumentParser(
        description="Upload/download Hugging Face Hub repos using hf/huggingface-cli.",
    )

    sub = p.add_subparsers(dest="command", required=True)

    up = sub.add_parser("upload", help="Upload a local folder to Hugging Face Hub.")
    up.add_argument(
        "folder",
        type=str,
        help="Local directory to upload. Repo name defaults to folder basename.",
    )
    up.add_argument(
        "--namespace",
        default=default_ns,
        help=f"Hugging Face namespace/user. Default: {default_ns} (from configs/hub/hf.yaml).",
    )
    up.add_argument(
        "--endpoint",
        default=None,
        help=f"Hugging Face Hub endpoint URL. Default: {default_ep}.",
    )
    up.add_argument(
        "--repo-name",
        default=None,
        help="Remote repo name. Default: sanitized basename of folder.",
    )
    up.add_argument(
        "--token",
        default=None,
        help="Hugging Face access token. Defaults to token in configs/hub/hf.yaml.",
    )
    up.add_argument(
        "--repo-type",
        choices=("model", "dataset", "space"),
        default="dataset",
        help="Repository type. Default: dataset.",
    )
    up.add_argument(
        "--commit-message",
        default=None,
        help="Optional commit message.",
    )
    up.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help=(
            "Top-level files/dirs per upload pass. "
            "Use 0 for one upload of the whole folder. Default: 20."
        ),
    )
    add_common_retry_args(up)

    down = sub.add_parser("download", help="Download a Hugging Face Hub repo.")
    down.add_argument(
        "repo_id",
        type=str,
        help="Remote repo id, e.g. RogersPyke/my_dataset.",
    )
    down.add_argument(
        "--repo-type",
        choices=("model", "dataset", "space"),
        default="dataset",
        help="Repository type. Default: dataset.",
    )
    down.add_argument(
        "--local-dir",
        default=None,
        help="Local output directory. If omitted, downloads to Hugging Face cache.",
    )
    down.add_argument(
        "--revision",
        default=None,
        help="Branch, tag, PR ref, or commit hash.",
    )
    down.add_argument(
        "--include",
        nargs="+",
        default=None,
        help='Allow patterns, e.g. --include "*.parquet" "*.json".',
    )
    down.add_argument(
        "--exclude",
        nargs="+",
        default=None,
        help='Ignore patterns, e.g. --exclude "*.tmp" ".git/*".',
    )
    down.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be downloaded without downloading.",
    )
    down.add_argument(
        "--endpoint",
        default=None,
        help=f"Hugging Face Hub endpoint URL. Default: {default_ep}.",
    )
    down.add_argument(
        "--token",
        default=None,
        help="Hugging Face access token. Defaults to token in configs/hub/hf.yaml.",
    )
    add_common_retry_args(down)

    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    cfg = load_hub_config()
    args = parse_args(argv, config=cfg)
    logger = _setup_logging(f"hf_{args.command}")

    cli = find_hf_cli(logger)
    if not cli:
        return 127

    token = resolve_token(getattr(args, "token", None), config=cfg)
    endpoint = resolve_endpoint(getattr(args, "endpoint", None), config=cfg)

    try:
        if args.command == "upload":
            folder = Path(args.folder).expanduser().resolve()
            if not folder.is_dir():
                logger.error("Not a directory: %s", folder)
                return 1

            namespace = resolve_namespace(args.namespace, config=cfg)
            if not namespace:
                logger.error("Missing namespace: pass --namespace or set username in %s", CONFIG_PATH)
                return 1
            base = args.repo_name or folder.name
            repo_id = make_repo_id(namespace, base)

            logger.info(
                "Upload config: endpoint=%s repo_id=%s folder=%s repo_type=%s",
                endpoint,
                repo_id,
                folder,
                args.repo_type,
            )

            ensure_repo_and_upload(
                cli=cli,
                token=token,
                endpoint=endpoint,
                repo_id=repo_id,
                folder=folder,
                repo_type=args.repo_type,
                logger=logger,
                commit_message=args.commit_message,
                batch_size=args.batch_size,
                max_retries=args.max_retries,
                retry_base_seconds=args.retry_base_seconds,
                retry_max_seconds=args.retry_max_seconds,
            )
            return 0

        if args.command == "download":
            repo_id = args.repo_id.strip()
            if not repo_id or "/" not in repo_id:
                logger.error("Invalid repo_id: %s. Expected format: namespace/name", repo_id)
                return 1

            local_dir = Path(args.local_dir).expanduser().resolve() if args.local_dir else None

            logger.info(
                "Download config: endpoint=%s repo_id=%s local_dir=%s repo_type=%s revision=%s",
                endpoint,
                repo_id,
                local_dir,
                args.repo_type,
                args.revision,
            )

            download_repo(
                cli=cli,
                token=token,
                endpoint=endpoint,
                repo_id=repo_id,
                repo_type=args.repo_type,
                local_dir=local_dir,
                revision=args.revision,
                include=args.include,
                exclude=args.exclude,
                dry_run=args.dry_run,
                logger=logger,
                max_retries=args.max_retries,
                retry_base_seconds=args.retry_base_seconds,
                retry_max_seconds=args.retry_max_seconds,
            )
            return 0

        logger.error("Unknown command: %s", args.command)
        return 2

    except subprocess.CalledProcessError:
        return 1
    except KeyboardInterrupt:
        logger.warning("Interrupted by user")
        return 130


if __name__ == "__main__":
    sys.exit(main())
