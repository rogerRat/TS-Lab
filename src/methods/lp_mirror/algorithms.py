"""LP-Mirror adapter delegating model and scorer to the pinned official repository."""
from __future__ import annotations

import sys
import numpy as np

from configs.paths import third_party_repo

LP_MIRROR_REVISION = "43d010171ad9dfa713bf9e3b5d90ff744e1ead29"


def official_lp_mirror_classes():
    """Import LinearProxy and ForwardINFSelector directly from third_parties/LP_Mirror."""
    root = third_party_repo(
        "LP_Mirror",
        expected_commit=LP_MIRROR_REVISION,
        env_var="GBDS_LP_MIRROR_SOURCE",
    )
    source_dir = root / "TS_Data_Selection"
    if not source_dir.is_dir():
        raise FileNotFoundError("LP-Mirror TS_Data_Selection directory missing: %s" % source_dir)
    if str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))
    from models.linear_proxy import LinearProxy
    from algorithm.forward_inf import ForwardINFSelector
    return LinearProxy, ForwardINFSelector


def lp_mirror_scores(original_losses: np.ndarray, adapted_losses: np.ndarray) -> np.ndarray:
    """ForwardINF score: source loss before target adaptation minus after."""
    original = np.asarray(original_losses, dtype=np.float32)
    adapted = np.asarray(adapted_losses, dtype=np.float32)
    if original.shape != adapted.shape:
        raise ValueError("LP-Mirror loss arrays must have identical shapes")
    return original - adapted
