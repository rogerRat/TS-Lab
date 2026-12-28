"""Unified provenance registry across all data-selection methods."""
from __future__ import annotations
from types import MappingProxyType
from typing import Callable, Iterable, Mapping
from ._contracts import BaselineContract
from .lets.contract import CONTRACT as LETS_CONTRACT
from .less.contract import CONTRACT as LESS_CONTRACT
from .tsds.contract import CONTRACT as TSDS_CONTRACT
from .lp_mirror.contract import CONTRACT as LP_MIRROR_CONTRACT
from .ltsv.contract import CONTRACT as LTSV_CONTRACT
from .logra.contract import CONTRACT as LOGRA_CONTRACT
from .rds_plus.contract import CONTRACT as RDS_PLUS_CONTRACT
from .loss_guided.contract import CONTRACT as LOSS_GUIDED_CONTRACT
from .ts_attr.contract import CONTRACT as TS_ATTR_CONTRACT

METHOD_CONTRACTS: Mapping[str, BaselineContract] = MappingProxyType({
    "lets": LETS_CONTRACT,
    "less": LESS_CONTRACT,
    "tsds": TSDS_CONTRACT,
    "lp_mirror": LP_MIRROR_CONTRACT,
    "ltsv": LTSV_CONTRACT,
    "logra": LOGRA_CONTRACT,
    "rds_plus": RDS_PLUS_CONTRACT,
    "loss_guided": LOSS_GUIDED_CONTRACT,
    "ts_attr": TS_ATTR_CONTRACT,
})
BASELINE_CONTRACTS = METHOD_CONTRACTS


def method_contract(name: str) -> BaselineContract:
    try:
        return METHOD_CONTRACTS[name]
    except KeyError as exc:
        raise ValueError("unknown method contract: %s" % name) from exc


baseline_contract = method_contract


def verify_static_identities(
    window_ids: Iterable[tuple[int, int]],
    locate: Callable[[int, int], int],
) -> None:
    """Prove every method output identity belongs to the authorized pool."""
    for fragment_id, start in window_ids:
        locate(int(fragment_id), int(start))
