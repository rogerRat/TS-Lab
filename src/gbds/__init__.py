"""Gradient-Based Data Selection (GBDS) for time series."""

from .core import (
    GBDSConfig,
    TimeSeriesFragment,
    WindowStartPoint,
    AdaptiveInterval,
    GradientTrajectory,
    CandidateWindow,
    compute_cosine_similarity,
    compute_inner_product,
)

__all__ = [
    "GBDSConfig",
    "TimeSeriesFragment",
    "WindowStartPoint",
    "AdaptiveInterval",
    "GradientTrajectory",
    "CandidateWindow",
    "compute_cosine_similarity",
    "compute_inner_product",
]
