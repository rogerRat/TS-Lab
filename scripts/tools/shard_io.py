"""Zero-copy NPZ shard memmap, bounded GPU cache, and overlapped matrix writes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import time
from typing import Callable
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import torch


def mapped_npz_array(
    path: Path,
    key: str = "sketches",
    *,
    expected_dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Memory-map an uncompressed NPZ array with copy-on-write private pages.

    Falls back to standard np.load when the entry is compressed or uses an
    unsupported NPY header version.
    """
    entry_name = key if key.endswith(".npy") else f"{key}.npy"
    target_dtype = np.dtype(expected_dtype)
    with ZipFile(path) as archive, path.open("rb") as stream:
        entry = archive.getinfo(entry_name)
        if entry.compress_type != ZIP_STORED or entry.flag_bits & 1:
            with np.load(path, allow_pickle=False) as data:
                return data[key]
        stream.seek(entry.header_offset)
        local_header = stream.read(30)
        if len(local_header) != 30 or local_header[:4] != b"PK\x03\x04":
            raise ValueError(f"Invalid local ZIP header: {path}")
        name_length, extra_length = struct.unpack_from("<HH", local_header, 26)
        header_start = entry.header_offset + 30 + name_length + extra_length
        stream.seek(header_start)
        version = np.lib.format.read_magic(stream)
        readers = {
            (1, 0): np.lib.format.read_array_header_1_0,
            (2, 0): np.lib.format.read_array_header_2_0,
        }
        if version not in readers:
            with np.load(path, allow_pickle=False) as data:
                return data[key]
        shape, fortran, dtype = readers[version](stream)
        offset = stream.tell()
        expected_bytes = int(np.prod(shape, dtype=np.int64)) * target_dtype.itemsize
        if dtype != target_dtype or fortran or offset - header_start + expected_bytes != entry.file_size:
            raise ValueError(f"Invalid stored array '{key}' in {path}")
    return np.memmap(path, mode="c", dtype=dtype, offset=offset, shape=shape)


class ResidentBlocks:
    """Hold a bounded prefix of immutable normalized candidate blocks on device."""

    def __init__(self, budget_bytes: int) -> None:
        if budget_bytes < 0:
            raise ValueError("budget_bytes must be non-negative")
        self.budget = int(budget_bytes)
        self.used = 0
        self.blocks: dict[int, tuple[tuple[torch.Tensor, ...], torch.Tensor]] = {}

    def put(self, key: int, vectors: tuple[torch.Tensor, ...], valid: torch.Tensor) -> bool:
        size = sum(item.numel() * item.element_size() for item in (*vectors, valid))
        if self.used + size <= self.budget:
            self.blocks[key] = (vectors, valid)
            self.used += size
            return True
        return False

    def get(self, key: int) -> tuple[tuple[torch.Tensor, ...], torch.Tensor] | None:
        return self.blocks.get(key)


def write_score_blocks(
    matrix: np.ndarray,
    rows: int,
    block_size: int,
    score_fn: Callable[[int, int], torch.Tensor],
    *,
    dtype: torch.dtype = torch.int16,
    trace_stream=None,
    progress_fn: Callable[[int, int, float], None] | None = None,
) -> None:
    """Overlap GPU scoring, async pinned D2H copy, and background mmap writes."""
    if rows <= 0 or block_size <= 0:
        raise ValueError("rows and block_size must be positive")
    slot_count = min(3, (rows + block_size - 1) // block_size)
    slots = [
        torch.empty((min(rows, block_size), matrix.shape[1]), dtype=dtype, pin_memory=True)
        for _ in range(slot_count)
    ]
    pending = [None] * slot_count
    copy_stream = torch.cuda.Stream()

    def commit(host: torch.Tensor, start: int, stop: int, events, submitted: float) -> None:
        compute_start, compute_end, copy_start, copy_end = events
        copy_end.synchronize()
        transfer_ready = time.monotonic()
        matrix[start:stop] = host[: stop - start].numpy()
        written = time.monotonic()
        if trace_stream is not None:
            trace_stream.write(
                json.dumps(
                    {
                        "start": start,
                        "end": stop,
                        "gpu_score_seconds": compute_start.elapsed_time(compute_end) / 1000.0,
                        "device_to_host_seconds": copy_start.elapsed_time(copy_end) / 1000.0,
                        "mmap_copy_seconds": written - transfer_ready,
                        "block_wall_seconds": written - submitted,
                        "timing_overlaps": True,
                    }
                )
                + "\n"
            )
        if progress_fn is not None:
            progress_fn(start, stop, written)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="score-mmap") as writer:
        for index, start in enumerate(range(0, rows, block_size)):
            slot = index % slot_count
            if pending[slot] is not None:
                pending[slot].result()
            host = slots[slot]
            stop = min(start + block_size, rows)
            submitted = time.monotonic()
            compute_start, compute_end, copy_start, copy_end = (
                torch.cuda.Event(enable_timing=True) for _ in range(4)
            )
            compute_start.record()
            values = score_fn(start, stop)
            compute_end.record()
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(compute_end)
                copy_start.record()
                host[: stop - start].copy_(values, non_blocking=True)
                copy_end.record()
                values.record_stream(copy_stream)
            pending[slot] = writer.submit(
                commit,
                host,
                start,
                stop,
                (compute_start, compute_end, copy_start, copy_end),
                submitted,
            )
        for future in pending:
            if future is not None:
                future.result()
