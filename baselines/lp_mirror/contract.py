"""Pinned upstream source and fidelity disclosure for lp_mirror."""
from baselines._contracts import BaselineContract

CONTRACT = BaselineContract(
    name="lp_mirror",
    paper="LP-Mirror (Scientific Reports 2026)",
    source_url="https://github.com/LP-Mirror/LP_Mirror.git",
    source_revision="43d010171ad9dfa713bf9e3b5d90ff744e1ead29",
    fidelity="official-source-adapter",
    preserved_core=(
        "official LinearProxy (TS_Data_Selection/models/linear_proxy.py)",
        "official ForwardINFSelector (TS_Data_Selection/algorithm/forward_inf.py)",
        "source proxy pre-training, target mirrored SGD adaptation, loss-drop scoring",
    ),
    static_framework_adaptations=(
        "feeds materialized univariate C/H windows shaped [B, L, 1] into official LinearProxy",
        "fixed feasible source pool and reference safe history",
        "safe-trajectory scaling replaces dataset/channel scaler inputs",
        "official top-k mode with fixed budget; overlapping windows remain eligible",
    ),
    unresolved_gaps=(),
)
