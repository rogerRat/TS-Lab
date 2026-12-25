"""Atomic artifact I/O, determinism, disk guards, and CUDA telemetry."""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_PROJECT_ROOT = str(_Path(__file__).resolve().parents[2])
for _source_path in (_PROJECT_ROOT, str(_Path(_PROJECT_ROOT) / "src")):
    if _source_path not in sys.path:
        sys.path.insert(0, _source_path)

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
from threading import Event, Thread
import time
from typing import Any, Iterable

import torch

from configs.logger import format_duration


def write_json(path: Path, payload: Any) -> None:
    """Atomically serialize JSON to disk via a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".partial")
    pending.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="ascii",
    )
    pending.replace(path)


def replace_or_check_json(path: Path, payload: Any) -> None:
    """Write a frozen contract JSON or fail if an existing one differs."""
    if path.exists():
        existing = json.loads(path.read_text(encoding="ascii"))
        normalized = json.loads(json.dumps(payload, sort_keys=True, allow_nan=False))
        if existing != normalized:
            raise ValueError(f"Frozen contract differs: {path}")
        return
    write_json(path, payload)


def mark_complete(directory: Path) -> Path:
    """Write a completion marker file inside an artifact directory."""
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / ".complete"
    marker.write_text("complete\n", encoding="ascii")
    return marker


def is_complete(directory: Path) -> bool:
    """Return whether an artifact directory carries its completion marker."""
    return (directory / ".complete").is_file()


@contextmanager
def stage(logger, name: str):
    """Log stage start/end events and elapsed wall duration."""
    started = time.monotonic()
    logger.info("stage=start name=%s", name)
    try:
        yield
    finally:
        logger.info("stage=end name=%s elapsed=%s", name, format_duration(time.monotonic() - started))


def configure_torch_determinism(
    *,
    threads: int = 1,
    allow_tf32: bool = False,
    allow_bf16_reduced_precision_reduction: bool = False,
    matmul_precision: str = "highest",
) -> None:
    """Disable reduced-precision matmul drift and cap CPU thread contention."""
    if threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision(matmul_precision)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
            allow_bf16_reduced_precision_reduction
        )


def ensure_free_disk(path: Path, required_bytes: int, *, reserve_bytes: int = 0) -> int:
    """Verify sufficient free disk space before generating large artifacts."""
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    needed = required_bytes + reserve_bytes
    if free < needed:
        raise RuntimeError(
            f"Insufficient disk space at {probe}: free={free} required={needed}"
        )
    return free


def reclaim_files(
    candidates: Iterable[Path],
    manifest_dir: Path,
    *,
    target_free_bytes: int,
    disk_probe_path: Path,
    logger=None,
) -> tuple[int, Path, int]:
    """Delete regular non-symlink candidate files until free disk reaches target."""
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest_dir / f"reclaimed-files-{time.time_ns()}.jsonl"
    count = 0
    with manifest.open("x", encoding="ascii", buffering=1) as stream:
        for path in candidates:
            if shutil.disk_usage(disk_probe_path).free >= target_free_bytes:
                break
            if not path.is_file() or path.is_symlink():
                continue
            info = path.lstat()
            path.unlink()
            count += 1
            stream.write(
                json.dumps(
                    {
                        "path": str(path),
                        "allocated_bytes": info.st_blocks * 512,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    free = shutil.disk_usage(disk_probe_path).free
    if logger is not None:
        logger.info(
            "stage=reclaim removed=%d free_bytes=%d manifest=%s",
            count,
            free,
            manifest,
        )
    if free < target_free_bytes:
        raise RuntimeError(
            f"Reclaimed storage remains below target: free={free} target={target_free_bytes}"
        )
    return count, manifest, free


@contextmanager
def cuda_memory_record(destination: Path, logger=None, *, interval_seconds: float = 2.0):
    """Sample process-local PyTorch CUDA allocator usage and write summaries."""
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")
    destination.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        yield
        return
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    stop = Event()
    samples: list[dict[str, float | int]] = []

    def sample() -> None:
        samples.append(
            {
                "elapsed_seconds": time.monotonic() - start,
                "allocated_bytes": torch.cuda.memory_allocated(),
                "reserved_bytes": torch.cuda.memory_reserved(),
            }
        )

    def summarize() -> dict[str, Any]:
        duration = samples[-1]["elapsed_seconds"] - samples[0]["elapsed_seconds"]

        def mean(key: str) -> float:
            if not duration:
                return float(samples[-1][key])
            weighted = sum(
                left[key] * (right["elapsed_seconds"] - left["elapsed_seconds"])
                for left, right in zip(samples, samples[1:])
            )
            return float(weighted / duration)

        return {
            "pid": os.getpid(),
            "scope": "pytorch_cuda_allocator",
            "interval_seconds": interval_seconds,
            "wall_seconds": duration,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "mean_allocated_bytes": mean("allocated_bytes"),
            "mean_reserved_bytes": mean("reserved_bytes"),
            "samples": samples,
        }

    def gather() -> None:
        last_report = start
        while not stop.wait(interval_seconds):
            sample()
            now = time.monotonic()
            if now - last_report >= 30.0:
                live = summarize()
                live.pop("samples", None)
                write_json(destination / "cuda-memory-live.json", live)
                last_report = now

    sample()
    thread = Thread(target=gather, name="cuda-memory-sampler", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        sample()
        stats = summarize()
        write_json(destination / "cuda-memory.json", stats)
        if logger is not None:
            logger.info(
                "stage=cuda-memory pid=%d peak_reserved_mib=%.1f mean_reserved_mib=%.1f",
                stats["pid"],
                stats["peak_reserved_bytes"] / 2**20,
                stats["mean_reserved_bytes"] / 2**20,
            )
