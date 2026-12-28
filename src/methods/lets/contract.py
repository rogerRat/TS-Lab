"""Pinned upstream source and fidelity disclosure for LETS (time-series LESS adaptation)."""
from methods._contracts import BaselineContract

CONTRACT = BaselineContract(
    name="lets",
    paper="LETS (Time-Series Adaptation of LESS, ICML 2024)",
    source_url="https://github.com/princeton-nlp/LESS.git",
    source_revision="8abf9628b9a814ac3045445eebc8ba3c908fdc78",
    fidelity="cross-modal-adaptation",
    preserved_core=(
        "LoRA warmup checkpoints [100, 500]",
        "4096-d CountSketch gradient projection",
        "cross-checkpoint averaging followed by Max-Cos / Linear-Cos / Linear-Dot / RR-Cos aggregation",
    ),
    static_framework_adaptations=(
        "bilateral pure SGD raw gradients (clean baseline avoiding Adam-Adam momentum inflation)",
        "univariate C+H sliding windows on Chronos-2 Small and Moirai 2.0 Small",
    ),
    unresolved_gaps=(
        "upstream LESS targets text LLMs; time-series windowing and forecasting loss are project adapters",
    ),
)
