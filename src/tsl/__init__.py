"""Shared shard-data schemas retained for the GBDS data pipeline.

Legacy selection policies, transfer solvers, grid/feature indexes and training
schedulers have been removed. GBDS algorithms live in the gbds package.
"""
from .spec.errors import TslProtocolError

__version__ = "0.1.0"
__all__ = ["TslProtocolError", "__version__"]
