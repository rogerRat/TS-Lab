"""Pinned upstream source and fidelity disclosure for logra (projected influence)."""
from baselines._contracts import BaselineContract

CONTRACT = BaselineContract(
    name="logra",
    paper="LoGra (ICLR 2025) / TRAK (ICML 2023)",
    source_url="https://github.com/logix-project/logix.git",
    source_revision="f576318d16818cd83de642ac29fbbab20d873368",
    fidelity="projected-subspace-approximation",
    preserved_core=(
        "empirical Fisher inversion with relative ridge damping",
        "source-side l-RelatIF self-influence normalization",
        "official logix-ai package installed in gbds conda environment for full KFAC/raw checks",
    ),
    static_framework_adaptations=(
        "operates directly on frozen 4096-d CountSketch LoRA gradient cache (no extra backprop)",
        "evaluated across checkpoints [100, 500] on the shared 1% budget",
    ),
    unresolved_gaps=(
        "projected_influence.py uses dense Cholesky in 4096-d sketch space rather than per-layer Kronecker LoGra",
    ),
)
