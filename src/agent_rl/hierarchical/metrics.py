"""Paired evaluation on one investigation per vessel, with repeated fits and failures."""
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from ..hybrid.metrics import bootstrap, write_csv
from ..hybrid.routing import UNIT


def _index(rows):
    """Check the crossed design without retaining actions or other trace fields."""
    runs = defaultdict(lambda: defaultdict(dict))
    ships = defaultdict(set)
    policies, seeds = set(), set()
    for number, row in enumerate(rows, 1):
        try:
            split, policy, vessel = row["split"], row["policy"], row["vessel"]
            budget, failure, tape, seed = row["budget"], row["failure"], row["tape"], row["seed"]
            ok, credits, calls = row["certified"], row["credits"], row["calls"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Incomplete record {number}") from exc
        if (not all(isinstance(s, str) and s for s in (split, policy, vessel))
                or any(type(i) is not int for i in (budget, tape, seed, credits, calls))
                or type(failure) not in (float, int) or not 0 <= failure <= 1
                or type(ok) is not bool or not 0 <= calls <= credits <= budget):
            raise ValueError(f"Invalid record {number}")
        block = runs[split, budget, float(failure)][tape]
        index = policy, seed, vessel
        if index in block:
            raise ValueError(f"Duplicate evaluation at record {number}")
        block[index] = int(ok), credits, calls
        ships[split].add(vessel)
        policies.add(policy)
        seeds.add(seed)
    if "hrl" not in policies or len(policies) < 2:
        raise ValueError("Need hrl and at least one baseline")
    for (split, budget, failure), tapes in runs.items():
        # Every distinct key is a member of this Cartesian product.
        size = len(ships[split]) * len(policies) * len(seeds)
        if any(len(block) != size for block in tapes.values()):
            raise ValueError(f"Unpaired vessels, policies or seeds in {split}, {budget}, {failure}")
    return runs, ships, sorted(policies), sorted(seeds)


def _round(value):
    return round(float(value), 6) or 0.0


def _stats(scores):
    """Aggregate an array with one row per vessel and columns success, credits, calls."""
    success, credits, calls = scores.mean(axis=0)
    return dict(certified=_round(scores[:, 0].sum()), coverage=_round(success),
                reward=_round(success - UNIT * credits), credits=_round(credits), calls=_round(calls))


def _paired(common, policies, scores):
    ref = scores[policies.index("hrl")]
    for policy, other in zip(policies, scores):
        if policy == "hrl":
            continue
        delta = ref - other
        d = delta[:, 0]
        record = dict(**common, policy="hrl", baseline=policy,
                      wins=int((d > 0).sum()), losses=int((d < 0).sum()), ties=int((d == 0).sum()))
        yield record, np.column_stack((d, d - UNIT * delta[:, 1]))


def summarize(rows, *, draws=10000, pooled_only=False):
    """Average seeds and, when pooled, failure tapes within each vessel.

    Wins compare mean coverage per vessel. Paired 95% intervals resample vessels
    conditional on the trained policies and supplied failure schedules. The seed
    table retains each tape even if the headline tables only show pooled results.
    """
    if type(draws) is not int or draws < 1:
        raise ValueError("Need a positive number of bootstrap draws")
    runs, ships, policies, seeds = _index(rows)
    summary, paired, by_seed = [], [], []
    comparisons = defaultdict(list)
    for (split, budget, failure), tapes in sorted(runs.items()):
        vessels = sorted(ships[split])
        keys = list(product(policies, seeds, vessels))
        shape = len(policies), len(seeds), len(vessels), 3
        total = np.zeros(shape, dtype=np.int64)
        n_tapes = len(tapes)
        labels = sorted(tapes)
        if n_tapes > 1 or pooled_only:
            labels.append("pooled")
        for tape in labels:
            if tape == "pooled":
                n = n_tapes
                values = total
            else:
                n = 1
                block = tapes.pop(tape)
                values = np.asarray([block[k] for k in keys], dtype=np.int64).reshape(shape)
                total += values
            common = dict(split=split, budget=budget, failure=failure, tape=tape,
                          cases=len(vessels), tapes=n, seeds=len(seeds))
            for policy, series in zip(policies, values):
                for seed, scores in zip(seeds, series):
                    by_seed.append(dict(**common, policy=policy, seed=seed, **_stats(scores / n)))
            if pooled_only and tape != "pooled":
                continue
            # Keep integer counts until the last division, so equal success
            # counts always tie regardless of their order across seeds or tapes.
            scores = values.sum(axis=1) / (n * len(seeds))
            for policy, data in zip(policies, scores):
                summary.append(dict(**common, policy=policy, **_stats(data)))
            comparisons[split].extend(_paired(common, policies, scores))

    for split, pairs in sorted(comparisons.items()):
        differences = np.column_stack([delta for _, delta in pairs])
        lo, hi = bootstrap(sorted(ships[split]), differences, draws)
        for i, (record, delta) in enumerate(pairs):
            for j, key in enumerate(("coverage", "reward")):
                record["delta_" + key] = _round(delta[:, j].mean())
                record[key + "_lo"] = _round(lo[2 * i + j])
                record[key + "_hi"] = _round(hi[2 * i + j])
            paired.append(record)
    return summary, paired, by_seed


def report(rows, directory, *, draws=10000, pooled_only=False):
    """Write three new UTF-8 CSVs in the experiment directory."""
    tables = summarize(rows, draws=draws, pooled_only=pooled_only)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for filename, records in zip(("summary.csv", "paired.csv", "seeds.csv"), tables):
        with (directory / filename).open("x", encoding="utf-8", newline="") as stream:
            write_csv(stream, records)
