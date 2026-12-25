"""Single-backward CountSketch projection for raw and Adam v-only gradients."""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_PROJECT_ROOT = str(_Path(__file__).resolve().parents[2])
for _source_path in (_PROJECT_ROOT, str(_Path(_PROJECT_ROOT) / "src")):
    if _source_path not in sys.path:
        sys.path.insert(0, _source_path)

from typing import Sequence

import numpy as np
import torch

from gradient.count_sketch import add_count_sketch

PROJECTION_KINDS = ("raw", "v-only")


class MomentProjector:
    """Compute raw and Adam second-moment preconditioned sketches in one backward pass."""

    def __init__(self, probe, adam_state, projection_dimension: int) -> None:
        if projection_dimension <= 0:
            raise ValueError("projection_dimension must be positive")
        self.probe = probe
        self.adam = adam_state
        self.projection_dimension = int(projection_dimension)
        self.hashers = probe.projector.hashers

    def precondition_v_only(self, index: int, gradient: torch.Tensor) -> torch.Tensor:
        """Scale gradient by Adam second-moment denominator sqrt(v_hat) + eps."""
        _, second = self.adam.moments[index]
        gradient = gradient.float()
        variance = torch.addcmul(
            second,
            gradient,
            gradient,
            value=(1.0 - self.adam.beta2) / self.adam.bias2,
        )
        return gradient / variance.sqrt_().add_(self.adam.eps)

    def zero_input_anchor(self) -> np.ndarray:
        """Project the standalone Adam m / (sqrt(v) + eps) update anchor."""
        projected = torch.zeros((1, self.projection_dimension), device=self.probe.device)
        for (first, second), hasher in zip(self.adam.moments, self.hashers):
            values = (first / (second.sqrt() + self.adam.eps))[None]
            add_count_sketch(projected, values, hasher.hashes, hasher.signs)
        return projected[0].cpu().numpy()

    def project_batch(
        self,
        windows: np.ndarray,
        kinds: Sequence[str] = PROJECTION_KINDS,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Project one batch of windows for raw, v-only, or both in one VJP pass."""
        requested = tuple(kinds)
        if not requested or any(kind not in PROJECTION_KINDS for kind in requested):
            raise ValueError(f"Unsupported projection kinds: {kinds}")
        if requested == ("raw",):
            loss, raw = self.probe._batched_gradient_sketch(windows)
            return loss, {"raw": raw}
        if requested == ("v-only",):
            loss, scaled = self.probe._batched_gradient_sketch(
                windows, project_gradient=self.precondition_v_only
            )
            return loss, {"v-only": scaled}

        accumulator = torch.zeros(
            (len(windows), self.projection_dimension), device=self.probe.device
        )
        offset, last, width = 0, -1, 0

        def project_both(index: int, gradient: torch.Tensor) -> torch.Tensor:
            nonlocal offset, last, width
            if index <= last:
                offset += width
            width = len(gradient)
            hasher = self.hashers[index]
            add_count_sketch(
                accumulator[offset : offset + width], gradient, hasher.hashes, hasher.signs
            )
            last = index
            return self.precondition_v_only(index, gradient)

        loss, scaled = self.probe._batched_gradient_sketch(
            windows, project_gradient=project_both
        )
        if offset + width != len(windows):
            raise RuntimeError("Raw CountSketch did not cover every VJP row")
        return loss, {"raw": accumulator.cpu().numpy(), "v-only": scaled}

    def project_rows(
        self,
        pool,
        rows: np.ndarray,
        *,
        batch_size: int,
        kinds: Sequence[str] = PROJECTION_KINDS,
    ) -> dict[str, np.ndarray]:
        """Project indexed windows in batches and assert finiteness."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        requested = tuple(kinds)
        result = {
            kind: np.empty((len(rows), self.projection_dimension), dtype=np.float32)
            for kind in requested
        }
        for start in range(0, len(rows), batch_size):
            end = min(start + batch_size, len(rows))
            losses, projections = self.project_batch(pool[rows[start:end]], requested)
            if not np.isfinite(losses).all():
                raise ValueError("Nonfinite projection loss")
            for label, vectors in projections.items():
                if not np.isfinite(vectors).all():
                    raise ValueError("Nonfinite projected gradient")
                result[label][start:end] = vectors
        return result
