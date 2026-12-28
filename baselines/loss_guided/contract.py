"""Provenance and fidelity disclosure for loss_guided."""
from baselines._contracts import BaselineContract

CONTRACT = BaselineContract(
    name="loss_guided",
    paper="Loss-Guided Pretraining Data Selection for TSFMs (arXiv:2609.37255)",
    source_url="https://arxiv.org/abs/2609.37255",
    source_revision="no-public-repo",
    fidelity="paper-equation-port",
    preserved_core=(
        "zero-shot native forecasting loss as difficulty proxy",
        "source/subset stratified proportional quota allocation",
        "median-centered moderate-difficulty interval selection",
    ),
    static_framework_adaptations=(
        "uses zero-shot native quantile loss from ckpt-0 cache on the frozen src-8192 pool",
    ),
    unresolved_gaps=(
        "no public official code repository available at audit time",
    ),
)
