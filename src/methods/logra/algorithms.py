"""LoGra / projected-influence numerical kernels independent of experiment paths."""
from __future__ import annotations

import torch


def empirical_fisher(bank: torch.Tensor, *, tile_size: int = 65536) -> torch.Tensor:
    """Compute empirical Fisher matrix (1/N) G^T G over a projected gradient bank."""
    matrix = torch.zeros((bank.shape[1], bank.shape[1]), device=bank.device, dtype=torch.float32)
    for batch in bank.split(tile_size):
        block = batch.float()
        matrix.addmm_(block.T, block, alpha=1 / len(bank))
    return matrix


def cholesky_factor(matrix: torch.Tensor, damping: float) -> tuple[torch.Tensor, float]:
    """Add relative diagonal ridge damping and return lower Cholesky factor."""
    ridge = float(matrix.diagonal().mean()) * damping
    if ridge <= 0:
        raise ValueError("Degenerate empirical Fisher")
    stabilized = matrix.clone()
    stabilized.diagonal().add_(ridge)
    return torch.linalg.cholesky(stabilized), ridge


def whiten_gradients(lower: torch.Tensor, gradients: torch.Tensor) -> torch.Tensor:
    """Solve L y = g^T to whiten gradients under the damped Fisher factor."""
    return torch.linalg.solve_triangular(lower, gradients.float().T.contiguous(), upper=False).T


def damped_relatif_scores(
    lower: torch.Tensor,
    bank: torch.Tensor,
    refs: torch.Tensor,
    *,
    tile_size: int = 65536,
) -> torch.Tensor:
    """Compute source-side l-RelatIF cosine influence scores in whitened space."""
    guide = whiten_gradients(lower, refs).mean(0)
    values = torch.empty(len(bank), device=bank.device)
    for start in range(0, len(bank), tile_size):
        stop = min(start + tile_size, len(bank))
        features = whiten_gradients(lower, bank[start:stop])
        norms = features.norm(dim=1)
        score = features @ guide / norms.clamp_min(1e-30)
        values[start:stop] = score.masked_fill(norms == 0, -torch.inf)
    return values
