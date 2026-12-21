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
from .quadrature import (
    AdaptiveQuadratureEngine,
    QuadratureResult,
    MidpointResidualComputer,
)
from .perturbation import (
    ReferencePerturbationEngine,
    MovingBlockBootstrap,
    ReferenceVersion,
)
from .selection import (
    StableRankingSelector,
    CandidateScore,
    FinalSelection,
)
from .pipeline import GBDSPipeline, GBDSRunReport
from .ads import ADSConfig, ADSMatch, ADSTrajectoryResult, ADSRunReport, ADSPipeline
from .crb import (
    CRBConfig,
    GradientBlock,
    CRBResult,
    BlockMatch,
    CRBRunReport,
    CRBEngine,
    CRBPipeline,
    match_blocks,
    top_unique_candidate_blocks,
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
    "AdaptiveQuadratureEngine",
    "QuadratureResult",
    "MidpointResidualComputer",
    "ReferencePerturbationEngine",
    "MovingBlockBootstrap",
    "ReferenceVersion",
    "StableRankingSelector",
    "CandidateScore",
    "FinalSelection",
    "GBDSPipeline",
    "GBDSRunReport",
    "ADSConfig",
    "ADSMatch",
    "ADSTrajectoryResult",
    "ADSRunReport",
    "ADSPipeline",
    "CRBConfig",
    "GradientBlock",
    "CRBResult",
    "BlockMatch",
    "CRBRunReport",
    "CRBEngine",
    "CRBPipeline",
    "match_blocks",
    "top_unique_candidate_blocks",
]
