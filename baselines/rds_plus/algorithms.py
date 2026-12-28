"""RDS+ frozen encoder representation extraction and positional pooling."""
from __future__ import annotations

import torch


def moirai_hidden(adapter, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract final Moirai 2.0 encoder patch representations via forward hook."""
    backbone = adapter.load()
    forecaster = adapter._forecast_wrapper(context.shape[1], 64)
    context = context[..., None]
    observed = torch.isfinite(context)
    inputs = forecaster._convert(
        backbone.patch_size,
        torch.where(observed, context, 0.0),
        observed,
        ~observed.squeeze(-1),
    )
    hidden = []
    handle = backbone.encoder.register_forward_hook(lambda module, incoming, value: hidden.append(value))
    try:
        backbone(*inputs, training_mode=False)
    finally:
        handle.remove()
    length = (context.shape[1] + backbone.patch_size - 1) // backbone.patch_size
    return hidden[0][:, :length].float(), inputs[1][:, :length].any(dim=-1)


def linear_position_pool(hidden: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
    """Pool observed patch representations with linearly increasing position weights."""
    weights = torch.cumsum(attention.to(torch.float32), dim=1) * attention
    pooled = (hidden * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True).clamp_min(1)
    if not torch.isfinite(pooled).all():
        raise ValueError("Nonfinite pooled encoder representation")
    return pooled


def extract_rds_features(adapter, pool, rows, batch: int) -> torch.Tensor:
    """Extract bfloat16 RDS+ pooled representations for selected window rows."""
    backbone = adapter.load()
    encoded = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for lower in range(0, len(rows), batch):
            windows = pool[rows[lower:lower + batch]]
            if adapter.spec.family == "chronos2":
                context = adapter._tensor(windows)
                observed = torch.isfinite(context)
                result, _, _, width = backbone.encode(
                    context=context,
                    context_mask=observed.to(context.dtype),
                    group_ids=adapter._independent_groups(context),
                )
                hidden = result.last_hidden_state[:, :width].float()
                _, attention, _ = backbone._prepare_patched_context(context=context, context_mask=observed)
            else:
                context = torch.as_tensor(windows, device=next(backbone.parameters()).device)
                hidden, attention = moirai_hidden(adapter, context)
            pooled = linear_position_pool(hidden, attention)
            encoded.append(pooled.to(torch.bfloat16))
    return torch.cat(encoded)
