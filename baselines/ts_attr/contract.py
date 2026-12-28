"""Provenance and fidelity disclosure for ts_attr."""
from baselines._contracts import BaselineContract

CONTRACT = BaselineContract(
    name="ts_attr",
    paper="TS-Attr (ICASSP 2026)",
    source_url="https://doi.org/10.1109/ICASSP55912.2026.11462456",
    source_revision="no-public-repo",
    fidelity="paper-equation-port",
    preserved_core=(
        "CPU statistical and spectral time-series attribute vectors",
        "source-standardized Euclidean nearest-neighbor matching",
        "unique round-robin neighborhood selection",
    ),
    static_framework_adaptations=(
        "14-dimensional compact window attribute vector over fixed C+H windows",
    ),
    unresolved_gaps=(
        "no public official code repository available at audit time",
    ),
)
