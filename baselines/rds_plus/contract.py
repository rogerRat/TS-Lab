"""Pinned upstream source and fidelity disclosure for rds_plus."""
from baselines._contracts import BaselineContract

CONTRACT = BaselineContract(
    name="rds_plus",
    paper="RDS+ (arXiv:2503.01807)",
    source_url="https://github.com/hamishivi/automated-instruction-selection.git",
    source_revision="df71a044d567976e37bebeae53cd59f992b1ea09",
    fidelity="algorithm-port",
    preserved_core=(
        "frozen final-layer hidden state extraction",
        "linearly increasing positional weighted pooling",
        "cosine similarity with unique round-robin selection",
    ),
    static_framework_adaptations=(
        "adapted from LLM token representations to Chronos-2 and Moirai 2.0 encoder patch representations",
        "masked pooling over observed context patches only",
    ),
    unresolved_gaps=(
        "upstream repository targets text instruction tuning; time-series encoder hooks are project adapters",
    ),
)
