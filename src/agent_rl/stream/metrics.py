"""Paired vessel inference and seed-by-tape diagnostics for streaming decisions."""
from array import array
from collections import defaultdict
from itertools import product
from math import isfinite
from pathlib import Path

import numpy as np

from ..hybrid.metrics import bootstrap, write_csv


def _index(rows, *, focal="rl", extra=()):
    """Index paired runs once. Callers validate any additional numeric fields."""
    width = 5 + len(extra)
    blocks = defaultdict(dict)
    vessels, targets, tapes = defaultdict(dict), defaultdict(dict), defaultdict(set)
    policies, seeds = set(), set()
    for number, row in enumerate(rows, 1):
        try:
            split, task, scenario = row["split"], row["task"], row["scenario"]
            policy, seed, tape, vessel = row["policy"], row["seed"], row["tape"], row["vessel"]
            target, alert, tick = row["target"], row["alert"], row["tick"]
            queries, failures, loss = row["queries"], row["failures"], row["loss"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Incomplete record {number}") from exc
        if (not all(isinstance(x, str) and x for x in (split, task, scenario, policy, vessel))
                or not all(type(x) is int or isinstance(x, np.integer)
                           for x in (seed, tape, tick, queries, failures))
                or not all(isinstance(x, (bool, np.bool_)) for x in (target, alert))
                or not 0 <= tick <= 5 or not 0 <= failures <= queries
                or type(loss) is bool or not isinstance(loss, (float, int, np.floating, np.integer))
                or not isfinite(loss) or loss < 0):
            raise ValueError(f"Invalid record {number}")
        if targets[split, task].setdefault(vessel, target) != target:
            raise ValueError(f"Inconsistent target at record {number}")
        policies.add(policy)
        seeds.add(seed)
        tapes[scenario].add(tape)
        # Offsets are shared by every policy and run in a split. A negative loss
        # marks a missing observation, even when the input is out of order.
        offset = width * vessels[split].setdefault(vessel, len(vessels[split]))
        block = blocks[split, task, scenario]
        key = policy, seed, tape
        if key not in block:
            block[key] = array("d")
        data = block[key]
        values = loss, alert, tick, queries, failures
        if extra:
            values += tuple(row[name] for name in extra)
        if offset >= len(data):
            if offset > len(data):
                data.extend(array("d", [-1]) * (offset - len(data)))
            data.extend(values)
        elif data[offset] < 0:
            data[offset:offset + width] = array("d", values)
        else:
            raise ValueError(f"Duplicate evaluation at record {number}")
    if focal not in policies or len(policies) < 2:
        raise ValueError(f"Need {focal} and at least one baseline")
    return blocks, vessels, targets, tapes, sorted(policies), sorted(seeds)


def _round(x):
    return round(float(x), 6) or 0.0


def _stats(values, target):
    """Each row is one run. Counts are per run and rates are per eligible vessel."""
    loss, alert, tick, queries, failures = values.transpose(2, 0, 1)
    positives = int(target.sum())
    negatives = len(target) - positives
    fp = alert[:, ~target].sum() / len(alert)
    fn = (1 - alert[:, target]).sum() / len(alert)
    return dict(loss=_round(loss.mean()), fp=_round(fp), fn=_round(fn),
                fpr=_round(fp / negatives) if negatives else None,
                fnr=_round(fn / positives) if positives else None,
                delay_minutes=_round(10 * tick.mean()), early=_round((tick < 5).mean()),
                immediate=_round((tick == 0).mean()), queries=_round(queries.mean()),
                failures=_round(failures.mean()))


def _counts(delta):
    """Positive differences favor RL. Ignore floating point cancellation noise."""
    wins, losses = int((delta > 1e-12).sum()), int((delta < -1e-12).sum())
    return dict(wins=wins, ties=len(delta) - wins - losses, losses=losses)


def summarize(rows, *, draws=10000):
    """Return policy means, paired 95% intervals and descriptive run stability.

    Loss differences are baseline minus RL. Resample vessels after averaging
    matched differences over seeds and tapes. The intervals are conditional on
    these fitted policies and tapes. Runs share vessels and are not independent.
    """
    if type(draws) is not int or draws < 1:
        raise ValueError("Need a positive number of bootstrap draws")
    blocks, vessels, targets, tapes, policies, seeds = _index(rows)
    summary, paired, stability = [], [], []
    comparisons = defaultdict(list)
    for split, task, scenario in sorted(blocks):
        ships = sorted(vessels[split])
        order = [vessels[split][ship] for ship in ships]
        schedules = sorted(tapes[scenario])
        runs = len(seeds) * len(schedules)
        block = blocks.pop((split, task, scenario))
        # Distinct run keys are a subset of this Cartesian product. Every run
        # must also have exactly one observation at every shared vessel offset.
        if (len(block) != len(policies) * runs
                or any(len(data) != 5 * len(ships) or -1 in data for data in block.values())):
            raise ValueError(f"Unpaired vessels, policies, seeds or tapes in {split}, {task}, {scenario}")
        target = np.array([targets[split, task][ship] for ship in ships])
        common = dict(split=split, task=task, scenario=scenario, cases=len(ships),
                      positives=int(target.sum()), seeds=len(seeds), tapes=len(schedules))
        costs = {}
        for policy in policies:
            values = np.stack([np.frombuffer(block[policy, seed, tape]).reshape(-1, 5)[order]
                               for seed, tape in product(seeds, schedules)])
            summary.append(dict(**common, policy=policy, **_stats(values, target)))
            costs[policy] = values[:, :, 0].copy()
        rl = costs.pop("rl")
        for baseline, other in costs.items():
            info = dict(**common, policy="rl", baseline=baseline)
            delta = other - rl
            by_ship, by_run = delta.mean(axis=0), delta.mean(axis=1)
            comparisons[split].append((info, by_ship))
            stability.append(dict(**info, runs=runs, **_counts(by_run),
                                  min_delta=_round(by_run.min()), max_delta=_round(by_run.max())))

    for split, pairs in sorted(comparisons.items()):
        # Reuse the same vessel draws across all contrasts in this split.
        differences = np.column_stack([delta for _, delta in pairs])
        lo, hi = bootstrap(sorted(vessels[split]), differences, draws)
        for i, (info, delta) in enumerate(pairs):
            paired.append(dict(**info, delta_loss=_round(delta.mean()), loss_lo=_round(lo[i]),
                               loss_hi=_round(hi[i]), **_counts(delta)))
    return summary, paired, stability


def report(rows, directory, *, draws=10000):
    """Write three new CSV files. Undefined error rates have empty cells."""
    directory = Path(directory)
    files = [directory / name for name in ("summary.csv", "paired.csv", "stability.csv")]
    for path in files:
        if path.exists():
            raise FileExistsError(path)
    tables = summarize(rows, draws=draws)
    directory.mkdir(parents=True, exist_ok=True)
    for path, records in zip(files, tables):
        with path.open("x", encoding="utf-8", newline="") as stream:
            write_csv(stream, records)
