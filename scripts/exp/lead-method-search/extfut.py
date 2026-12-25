"""Construct extfut experts and select from projected source gradients."""

from dataclasses import dataclass
import heapq

import numpy as np
import torch

from scoring import ranked_prefix

VARIANTS = ("recency", "holt", "ridge")
SELECTORS = ("rr", "linear")
EXPERT_BLOCK = 16
SOURCE_BLOCK = 65536
SHORT_HISTORY = 3


@dataclass
class Experts:
    directions: np.ndarray
    weights: np.ndarray
    clip: bool


def forecast_count(history_count, planned_test_count, ratio_percent):
    return int(min(planned_test_count, max(1, history_count * ratio_percent // 100)))


def holt_weights(times, steps, options):
    """Propagate missing ticks without treating them as observed scores."""
    alpha, beta = options["alpha"], options["beta"]
    phi = options["short_phi"] if len(times) <= SHORT_HISTORY else options["phi"]
    level = np.zeros(len(times), dtype=np.float64)
    level[0] = 1
    trend = np.zeros_like(level)
    for index in range(1, len(times)):
        gap = int(times[index] - times[index - 1] - 1)
        level = level + phi * (1 - phi ** gap) / (1 - phi) * trend
        trend = phi ** gap * trend
        next_level = (1 - alpha) * (level + phi * trend)
        next_level[index] += alpha
        trend = beta * (next_level - level) + (1 - beta) * phi * trend
        level = next_level
    offset = np.arange(1, steps + 1) - times[-1]
    damping = phi * (1 - phi ** offset) / (1 - phi)
    return level[:, None] + trend[:, None] * damping


def ridge_weights(times, steps, options):
    decay = options["decay"]
    penalty = options["short_penalty"] if len(times) <= SHORT_HISTORY else options["penalty"]
    # Shift the weight exponents to avoid underflow when the latest rows are missing.
    # Rescale the penalty by the same factor through the equivalent centered solution.
    weights = decay ** (times[-1] - times)
    weights /= weights.sum()
    center = weights @ times
    centered = times - center
    variance = weights @ centered ** 2
    raw_mass = np.sum(decay ** (-times))
    factor = raw_mass / (raw_mass * variance + penalty)
    targets = np.arange(1, steps + 1)
    return weights[:, None] * (1 + centered[:, None] * (targets - center) * factor)


def forecast_weights(method, times, steps, options):
    if len(times) == 1:
        return np.ones((1, steps), dtype=np.float64)
    if method == "holt":
        return holt_weights(times, steps, options)
    return ridge_weights(times, steps, options)


def build_experts(method, ids, directions, valid, details, width, horizon, stride, options):
    """Group by original series ordinal and preserve offsets on the stride grid."""
    experts, weights, records = [], [], []
    starts = np.searchsorted(ids[:, 0], np.arange(len(details) + 1))
    for ordinal, detail in enumerate(details):
        first, last = starts[ordinal:ordinal + 2]
        mask = valid[first:last]
        times = (ids[first:last, 1] + width - detail["safe_end"]) // stride
        times = times[mask]
        retained = directions[first:last][mask]
        safe_end, test_start, test_end = (int(detail[key]) for key in ("safe_end", "test_start", "test_end"))
        planned = max(0, (test_end - test_start - horizon) // stride + 1)
        count = forecast_count(last - first, planned, options["forecast_ratio_percent"]) if len(times) else 0
        record = dict(series=ordinal, item_id=detail["item_id"], channel=detail["channel"],
                      history_windows=int(last - first), valid_windows=len(times),
                      planned_test_windows=planned, forecast_steps=count,
                      safe_end=safe_end, test_start=test_start, gap_to_test=test_start - safe_end,
                      expert_count=0)
        if method == "recency" and len(times):
            recency = np.exp2((times - times[-1]) / options["recency_half_life"])
            recency = np.maximum(recency, np.finfo(np.float64).tiny)
            experts.append(retained)
            weights.append(recency * (len(times) / recency.sum()))
            record["expert_count"] = len(times)
        elif method != "recency" and count:
            projection = forecast_weights(method, times, count, options[method])
            experts.append((projection.T @ retained).astype(np.float32))
            weights.append(np.ones(count))
            record["expert_count"] = count
        records.append(record)
    if not experts:
        return None, records
    return Experts(np.concatenate(experts), np.concatenate(weights), method != "recency"), records


def rr_turns(weights, count):
    """Give a turn to the expert with the smallest next weighted finish time."""
    if np.all(weights == weights[0]):
        yield from (step % len(weights) for step in range(count))
        return
    heap = [(1.0 / weight, expert, 1) for expert, weight in enumerate(weights)]
    heapq.heapify(heap)
    for _ in range(count):
        _, expert, number = heap[0]
        yield expert
        heapq.heapreplace(heap, ((number + 1) / weights[expert], expert, number + 1))


def score_rows(directions, source, clip):
    scores = directions @ source.T
    if clip:
        scores.clamp_(-1, 1)
    return scores


def linear_select(source, eligible, experts, count, logger):
    directions = torch.from_numpy(experts.directions).to(source.device)
    weights = torch.from_numpy((experts.weights / experts.weights.sum()).astype(np.float32)).to(source.device)
    if not experts.clip:
        scores = (source @ (weights @ directions)).cpu().numpy()
    else:
        scores = np.empty(len(source), dtype=np.float32)
        for start in range(0, len(source), SOURCE_BLOCK):
            end = min(start + SOURCE_BLOCK, len(source))
            section = source[start:end]
            aggregate = torch.zeros(len(section), dtype=torch.float32, device=source.device)
            for offset in range(0, len(directions), EXPERT_BLOCK):
                block = slice(offset, offset + EXPERT_BLOCK)
                aggregate += weights[block] @ score_rows(directions[block], section, clip=True)
            scores[start:end] = aggregate.cpu().numpy()
            if end == len(source) or end % (8 * SOURCE_BLOCK) == 0:
                logger.info("stage=linear-scoring candidates=%d/%d", end, len(source))
    scores[~eligible] = -np.inf
    return ranked_prefix(scores, count)


def rank_block(directions, source, available, clip, count):
    """GPU top-k with stable candidate-order tie handling at the boundary."""
    scores = score_rows(directions, source, clip)
    scores.masked_fill_(~available, -torch.inf)
    width = min(count + 1, len(available))
    best, rows = scores.topk(width, dim=1)
    values = best.cpu().numpy()
    indices = rows.cpu().numpy()
    rankings = np.empty((len(directions), count), dtype=np.int32)
    for i, (row, value) in enumerate(zip(indices, values)):
        if width > count and value[count - 1] == value[count]:
            rankings[i] = ranked_prefix(scores[i].cpu().numpy(), count)
        else:
            order = np.lexsort((row[:count], -value[:count]))
            rankings[i] = row[:count][order]
    return rankings


def rr_select(source, eligible, experts, count, logger):
    directions = torch.from_numpy(experts.directions).to(source.device)
    available = torch.as_tensor(eligible, device=source.device)
    num_experts = len(directions)
    prefix = min(count, max(16, 4 * ((count + num_experts - 1) // num_experts)))
    offsets = np.arange(0, num_experts, EXPERT_BLOCK)
    initial = np.empty((num_experts, prefix), dtype=np.int32)
    for start in offsets:
        stop = min(start + EXPERT_BLOCK, num_experts)
        initial[start:stop] = rank_block(directions[start:stop], source, available, experts.clip, prefix)
        if stop == num_experts or stop % 256 == 0:
            logger.info("stage=rr-ranking experts=%d/%d prefix=%d", stop, num_experts, prefix)
    expanded = {}
    taken = np.zeros(len(eligible), dtype=bool)
    cursors = np.zeros(num_experts, dtype=np.int64)
    chosen = np.empty(count, dtype=np.int64)
    for step, expert in enumerate(rr_turns(experts.weights, count)):
        row = expanded.get(expert, initial[expert])
        cursor = cursors[expert]
        while cursor < len(row) and taken[row[cursor]]:
            cursor += 1
        if cursor == len(row):
            start = expert // EXPERT_BLOCK * EXPERT_BLOCK
            padded = directions[start:start + EXPERT_BLOCK]
            current = torch.as_tensor(eligible & ~taken, device=source.device)
            # Use the original score block shape to keep the same FP32 scores.
            scores = score_rows(padded, source, experts.clip)[expert - start:expert - start + 1]
            scores.masked_fill_(~current, -torch.inf)
            width = min(2 * len(row), count - step)
            row = ranked_prefix(scores[0].cpu().numpy(), width).astype(np.int32)
            expanded[expert] = row
            cursor = 0
        chosen[step] = row[cursor]
        taken[row[cursor]] = True
        cursors[expert] = cursor + 1
        if (step + 1) % 32768 == 0 or step + 1 == count:
            logger.info("stage=rr-selection selected=%d/%d extended_experts=%d", step + 1, count, len(expanded))
    return chosen


def select(source, eligible, experts, count, selector, logger):
    if not 0 < count <= eligible.sum():
        raise ValueError("Selection budget exceeds the valid source pool")
    if selector == "linear":
        return linear_select(source, eligible, experts, count, logger)
    return rr_select(source, eligible, experts, count, logger)
