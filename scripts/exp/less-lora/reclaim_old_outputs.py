"""Reclaim prior experiment intermediates while preserving result material."""
import argparse
import json
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "outputs"
DESTINATION = OUTPUT / "less-lora/resources"
GIB = 2**30


def candidates():
    lead = OUTPUT / "lead-v0-gradient-alignment"
    method = OUTPUT / "lead-method-search"
    for root in (lead / "assets/source_sketches", method / "p0-fullgrad-pressure/gradients"):
        yield from sorted(root.rglob("*.npz"))
    for root in (method / "route-a", method / "p0-union-controls", lead / "tasks"):
        yield from sorted(path for path in root.rglob("*") if path.name in (
            "model.safetensors", "adapter_model.safetensors", "pytorch_model.bin"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimum-free-gib", type=int, required=True)
    args = parser.parse_args()
    target = args.minimum_free_gib * GIB
    DESTINATION.mkdir(parents=True, exist_ok=True)
    manifest = DESTINATION / f"reclaimed-files-{time.time_ns()}.jsonl"
    count = 0
    with manifest.open("x", buffering=1) as stream:
        for path in candidates():
            if shutil.disk_usage(OUTPUT).free >= target:
                break
            if not path.is_file() or path.is_symlink():
                continue
            info = path.lstat()
            path.unlink()
            count += 1
            stream.write(json.dumps(dict(path=path.relative_to(ROOT).as_posix(),
                                        allocated_bytes=info.st_blocks * 512)) + "\n")
    free = shutil.disk_usage(OUTPUT).free
    print(f"Removed {count} intermediate files; free {free/GIB:.2f} GiB; manifest {manifest}", flush=True)
    if free < target:
        raise RuntimeError(f"Reclaimed storage remains below {args.minimum_free_gib} GiB")


if __name__ == "__main__":
    main()

