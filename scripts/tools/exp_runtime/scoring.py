"""Window-wise gradient sketches and deterministic cosine ranking (delegated to methods.lets)."""
from methods.lets.algorithms import linear_top_rows, ranked_prefix, round_robin, unit_rows

__all__ = ["linear_top_rows", "ranked_prefix", "round_robin", "unit_rows"]
