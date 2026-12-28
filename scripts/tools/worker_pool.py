"""Compatibility re-export for runtime.worker_pool."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / 'src')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.worker_pool import (  # noqa: E402, F401
    ReadyJobDispatcher,
    WorkerPool,
    benchmark_worker_concurrency,
    run_workers,
    tune_worker_concurrency,
)
