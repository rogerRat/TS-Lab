"""Overlap dense score computation, pinned host transfer, and mapped-file writes."""
from concurrent.futures import ThreadPoolExecutor
import json
import time

import torch


def write_blocks(matrix, rows, block_size, score, trace, progress):
    slot_count = min(3, (rows + block_size - 1) // block_size)
    slots = [torch.empty((min(rows, block_size), matrix.shape[1]), dtype=torch.int16,
                         pin_memory=True) for _ in range(slot_count)]
    pending = [None] * slot_count
    copy_stream = torch.cuda.Stream()

    def commit(host, start, stop, events, submitted):
        compute_start, compute_end, copy_start, copy_end = events
        copy_end.synchronize()
        transfer_ready = time.monotonic()
        matrix[start:stop] = host[:stop-start].numpy()
        written = time.monotonic()
        trace.write(json.dumps(dict(
            start=start, end=stop, gpu_score_seconds=compute_start.elapsed_time(compute_end)/1000,
            device_to_host_seconds=copy_start.elapsed_time(copy_end)/1000,
            mmap_copy_seconds=written-transfer_ready, block_wall_seconds=written-submitted,
            timing_overlaps=True)) + "\n")
        progress(start, stop, written)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="score-mmap") as writer:
        for index, start in enumerate(range(0, rows, block_size)):
            slot = index % slot_count
            if pending[slot] is not None:
                pending[slot].result()
            host = slots[slot]
            stop = min(start+block_size, rows)
            submitted = time.monotonic()
            compute_start, compute_end, copy_start, copy_end = (
                torch.cuda.Event(enable_timing=True) for _ in range(4))
            compute_start.record()
            values = score(start, stop)
            compute_end.record()
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(compute_end)
                copy_start.record()
                host[:stop-start].copy_(values, non_blocking=True)
                copy_end.record()
                values.record_stream(copy_stream)
            pending[slot] = writer.submit(commit, host, start, stop,
                                          (compute_start, compute_end, copy_start, copy_end), submitted)
        for future in pending:
            future.result()
