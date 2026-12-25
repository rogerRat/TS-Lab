"""Select, train, and report the two LESS-LoRA v0 follow-up batches."""
import argparse
from itertools import product
import time

import numpy as np
import torch

from core import ARCHIVE, CONFIG, CORRECTED, MATRIX, OPTIONS, OUT, ROOT, SEEDS, SGD, TASKS
from core import complete, format_duration, json, logger_for, replace_or_check_json, stage, task_data, write_json
from dense_scores import CandidateBank, ROW_BLOCK, replay_rr
from experiment import destination, read_candidate_pool, splits, train_cells
import report

UNIFORM = "hist-uniform-n"
BLOCK = "hist-block-cos"
CHECKPOINTS = tuple(OPTIONS["score_checkpoints"])
BUDGET = OPTIONS["budget"]
BLOCK_SIZES = (16, 32)
CONFIG_PATH = ROOT / "configs/exp/less-lora/followups.json"


def selection_file(root, code, name):
    return root / "selections" / code / name / "rows.npz"


def save_selection(root, source, code, name, rows, metadata):
    budget = metadata.get("budget", BUDGET)
    if rows.shape != (budget,) or len(np.unique(rows)) != budget or not (
        (0 <= rows).all() and (rows < len(source)).all()
    ):
        raise ValueError(f"Invalid selection rows: {code}/{name}")
    path = selection_file(root, code, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".partial").open("wb") as stream:
        np.savez(stream, rows=rows, ids=source.ids[rows])
    path.with_suffix(".partial").replace(path)
    write_json(path.parent / "selection.json", metadata)
    complete(path.parent)


def uniform_rows(history, safe, n, rng):
    distance = safe[history.ids[:, 0]] - (history.ids[:, 1] + history.width)
    order = np.argsort(-distance, kind="stable")
    bounds = np.arange(n + 1, dtype=np.int64) * len(order) // n
    return order[rng.integers(bounds[:-1], bounds[1:])]


def uniform_selection(root, bank, code, seed, logger):
    path = selection_file(root, code, UNIFORM)
    if (path.parent / ".complete").is_file():
        return
    history, test, _, safe = task_data(code)
    n = len(splits(history, test, safe)["b"])
    rng = np.random.default_rng([seed, int(code)])
    requested = uniform_rows(history, safe, n, rng)
    cached = OUT / "score-matrices" / code / "hist-cos"
    valid_candidates = bank.valid(CHECKPOINTS)
    if int(valid_candidates.sum()) < BUDGET:
        raise ValueError("Insufficient eligible candidate windows")
    if (cached / "scores.npy").is_file():
        contract = json.loads((cached / "contract.json").read_text())
        lookup = {row: index for index, row in enumerate(contract["reference_original_rows"])}
        refs = np.array([lookup[row] for row in requested if row in lookup], dtype=np.int64)
        scores = np.load(cached / "scores.npy", mmap_mode="r", allow_pickle=False)
    else:
        eligible, vectors, norms = bank.references(OUT, code, "hist", history, CHECKPOINTS)
        lookup = {row: index for index, row in enumerate(eligible)}
        refs = np.array([lookup[row] for row in requested if row in lookup], dtype=np.int64)
        scores = np.empty((len(refs), len(bank.source)), dtype=np.int16)
        for start in range(0, len(refs), ROW_BLOCK):
            ids = refs[start:start + ROW_BLOCK]
            block = bank.score([v[ids] for v in vectors], [v[ids] for v in norms],
                               CHECKPOINTS, "cos", valid_candidates)
            scores[start:start + len(ids)] = block.cpu().numpy()
        refs = np.arange(len(refs))
    if len(refs) != n:
        raise ValueError(f"Selected history windows must all have nonzero projections: {code} ({len(refs)}/{n})")
    trace = []
    rows = replay_rr(scores, refs, valid_candidates, BUDGET, False, trace)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path.parent / "replay-blocks.json", trace)
    save_selection(root, bank.source, code, UNIFORM, rows, dict(
        requested_history_ids=history.ids[requested].tolist(), requested_rows=n,
        valid_rows=len(refs), reused_scores=isinstance(scores, np.memmap)))
    logger.info("stage=uniform-selection task=%s references=%d/%d", code, len(refs), n)


def partition(ids, size):
    order = np.lexsort((ids[:, 1], ids[:, 0]))
    boundaries = np.flatnonzero(np.diff(ids[order, 0])) + 1
    blocks = [block for series in np.split(order, boundaries)
              for block in np.array_split(series, max(1, len(series) // size))]
    lengths = np.array([len(block) for block in blocks])
    flat = np.concatenate(blocks)
    membership = np.empty(len(ids), dtype=np.int64)
    membership[flat] = np.repeat(np.arange(len(blocks)), lengths)
    first = np.array([block.min() for block in blocks])
    return blocks, lengths, membership, first


def unit_rows(values):
    norms = torch.linalg.vector_norm(values, dim=1, keepdim=True)
    return values / torch.where(norms > 0, norms, 1.0)


def block_scores(source, partitions, histories, logger, *, candidate_root=None,
                 reference_root=OUT, checkpoints=CHECKPOINTS):
    candidate_root = candidate_root or (OUT if SGD else ARCHIVE)
    accumulated = {size: np.zeros((len(histories), len(parts[0])), dtype=np.float32)
                   for size, parts in partitions.items()}
    shard_size = CONFIG["shard_rows"]
    for point in checkpoints:
        with stage(logger, f"block-aggregation/ckpt-{point}"):
            sums = {size: np.zeros((len(parts[0]), CONFIG["projection_dimension"]), dtype=np.float32)
                    for size, parts in partitions.items()}
            cache = f"s01-grad-cache/ckpt-{point}"
            for start in range(0, len(source), shard_size):
                stop = min(start + shard_size, len(source))
                path = candidate_root / cache / f"source/{start:08d}.npz"
                with np.load(path, allow_pickle=False) as shard:
                    if not np.array_equal(shard["ids"], source.ids[start:stop]):
                        raise ValueError(f"Source IDs changed: {path}")
                    updates = shard["sketches"] if SGD else -shard["sketches"]
                for size, (_, _, memberships, _) in partitions.items():
                    labels = memberships[start:stop]
                    order = np.argsort(labels, kind="stable")
                    sorted_labels = labels[order]
                    cuts = np.r_[0, np.flatnonzero(np.diff(sorted_labels)) + 1]
                    sums[size][sorted_labels[cuts]] += np.add.reduceat(updates[order], cuts, axis=0)
            refs = []
            for code, history in histories.items():
                path = reference_root / cache / code / "hist.npz"
                with np.load(path, allow_pickle=False) as shard:
                    if not np.array_equal(shard["ids"], history.ids):
                        raise ValueError(f"History IDs changed: {path}")
                    refs.append(shard["sketches"].mean(axis=0))
            references = torch.as_tensor(np.stack(refs), device="cuda")
            if torch.any(torch.linalg.vector_norm(references, dim=1) == 0):
                raise ValueError(f"Zero mean reference at checkpoint {point}")
            references = unit_rows(references)
            for size, vectors in sums.items():
                lengths = partitions[size][1]
                for start in range(0, len(vectors), shard_size):
                    stop = min(start + shard_size, len(vectors))
                    means = torch.as_tensor(vectors[start:stop], device="cuda")
                    count = torch.as_tensor(lengths[start:stop], dtype=torch.float32, device="cuda")
                    means.div_(count[:, None])
                    scores = (references @ unit_rows(means).T) * torch.sqrt(count / (count + size))
                    accumulated[size][:, start:stop] += scores.cpu().numpy() / len(checkpoints)
            del sums
    return accumulated


def block_selections(root, source, codes, logger, *, sizes=BLOCK_SIZES, budget=BUDGET,
                     candidate_root=None, reference_root=OUT, checkpoints=CHECKPOINTS):
    pending = [size for size in sizes if any(
        not (selection_file(root, code, f"{BLOCK}-b{size}").parent / ".complete").is_file()
        for code in codes)]
    if not pending:
        return
    partitions = {size: partition(source.ids, size) for size in pending}
    histories = {code: task_data(code)[0] for code in codes}
    results = block_scores(source, partitions, histories, logger, candidate_root=candidate_root,
                           reference_root=reference_root, checkpoints=checkpoints)
    for size, (blocks, lengths, _, first) in partitions.items():
        for index, code in enumerate(codes):
            name = f"{BLOCK}-b{size}"
            if (selection_file(root, code, name).parent / ".complete").is_file():
                continue
            scores = results[size][index]
            if not np.isfinite(scores).all():
                raise ValueError(f"Nonfinite block scores: {code}/{size}")
            ranked = np.lexsort((first, -scores))
            count = np.searchsorted(np.cumsum(lengths[ranked]), budget, side="left") + 1
            used = ranked[:count]
            rows = np.concatenate([blocks[i] for i in used])[:budget]
            save_selection(root, source, code, name, rows, dict(
                block_size=size, budget=budget, total_blocks=len(blocks), candidate_windows=int(lengths.sum()),
                selected_blocks=int(count), selected_block_scores=scores[used].tolist()))


def run(batch, config):
    assert CORRECTED
    if not (OUT / ".complete").is_file():
        raise RuntimeError("The adam-sgd parent batch must finish first")
    if batch == UNIFORM:
        if config["uniform_sampling"] != "one_per_rank_stratum":
            raise ValueError("Uniform sampling rule has not been confirmed")
        arms = {f"s2-{UNIFORM}": UNIFORM}
        controls = {f"s2-{UNIFORM}": ("s1-slct-hist-rr-cos", "s2-hist-recent-n")}
    else:
        if config["block_checkpoint_merge"] != "equal_score_mean" or (
            config["block_training_schedule"] != "after_parent_both_lanes"
        ):
            raise ValueError("Block checkpoint merge and training schedule have not been confirmed")
        arms = {f"s1-{lane}-{BLOCK}-b{size}": f"{BLOCK}-b{size}"
                for lane, size in product(("slct", "union"), BLOCK_SIZES)}
        controls = {arm: (f"s1-base-{arm.split('-')[1]}-rand",
                          *(item for item in MATRIX if item.startswith(
                              f"s1-{arm.split('-')[1]}-hist-"))) for arm in arms}
    logger = logger_for(batch)
    root = OUT / "followups" / batch
    if (root / ".complete").is_file():
        return
    root.mkdir(parents=True, exist_ok=True)
    codes = list(TASKS)
    for control in set(sum(controls.values(), ())):
        for seed, code in product(SEEDS, codes):
            if not (destination(OUT, control, seed, code) / ".complete").is_file():
                raise ValueError(f"Missing paired control: {control}/{seed}/{code}")
        for seed in SEEDS:
            name = f"{control}-seed-{seed}"
            if not (root / name).is_symlink():
                (root / name).symlink_to(OUT / name, target_is_directory=True)
    chosen = json.loads((ARCHIVE / "s00-lora-calib/chosen.json").read_text())
    workers = json.loads((OUT / "parallel-schedule.json").read_text())["exclusive_workers"]
    contract = dict(batch=batch, config=config, checkpoints=CHECKPOINTS, workers=workers,
                    budget=BUDGET, chosen=chosen, seeds=SEEDS, arms=list(arms), controls=controls)
    contract = json.loads(json.dumps(contract))
    replace_or_check_json(root / "contract.json", contract)
    logger.info("stage=config settings=%s output=%s", contract, root)
    begun = time.monotonic()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with stage(logger, "frozen-inputs"):
        source = read_candidate_pool(OPTIONS["source_windows"])
    with stage(logger, "selection"):
        if batch == UNIFORM:
            pending = [code for code in codes if not (
                selection_file(root, code, UNIFORM).parent / ".complete").is_file()]
            if pending:
                bank = CandidateBank(root, source, CHECKPOINTS, logger)
                started = time.monotonic()
                for index, code in enumerate(pending, 1):
                    uniform_selection(root, bank, code, config["sampling_seed"], logger)
                    eta = (time.monotonic() - started) * (len(pending) - index) / index
                    logger.info("stage=selection tasks=%d/%d eta=%s", index, len(pending), format_duration(eta))
                del bank
        else:
            block_selections(root, source, codes, logger)
        torch.cuda.empty_cache()
    plans = {code: {arm: selection_file(root, code, name) for arm, name in arms.items()}
             for code in codes}
    with stage(logger, "training"):
        for seed in SEEDS:
            train_cells(root, source, codes, chosen, tuple(arms), plans, (seed,), BUDGET, workers,
                        logger, steps=CONFIG["training_steps"])
    with stage(logger, "paired-reporting"):
        comparisons = [report.compare(root, (arm, None), (control, None), codes, SEEDS, {"all": codes})
                       for arm in arms for control in controls[arm]]
        write_json(root / "paired.json", comparisons)
    complete(root)
    logger.info("stage=summary output=%s elapsed=%s", root, format_duration(time.monotonic() - begun))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", choices=(UNIFORM, BLOCK))
    args = parser.parse_args()
    settings = json.loads(CONFIG_PATH.read_text())
    run(args.batch, settings[args.batch])
