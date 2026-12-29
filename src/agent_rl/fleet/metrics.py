"""Pair whole queues. A ship's outcome can depend on all earlier allocations."""
from array import array
from collections import defaultdict
import csv
from itertools import product
from math import isfinite
from pathlib import Path

import numpy as np

from .env import SIZE

WIDTH = 7
FOCAL = "residual"


def _index(rows):
    """Consume an unordered generator, retaining seven doubles per vessel-run."""
    blocks, fleets = defaultdict(dict), defaultdict(dict)
    ships, places, labels = {}, {}, {}
    tasks, budgets, policies, seeds, tapes = set(), set(), set(), set(), set()
    for i, row in enumerate(rows, 1):
        try:
            day, task, budget = row["day"], row["task"], row["budget"]
            policy, seed, tape = row["policy"], row["seed"], row["tape"]
            fleet, pos, ship = row["fleet"], row["position"], row["vessel"]
            y, alert, tick = row["target"], row["alert"], row["tick"]
            calls, failed, before = row["queries"], row["failures"], row["before"]
            override, loss = row["override"], row["loss"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Incomplete record {i}") from exc
        if (not all(isinstance(s, str) and s for s in (day, task, policy, fleet, ship))
                or not all(type(v) is int or isinstance(v, np.integer)
                           for v in (budget, seed, tape, pos, tick, calls, failed, before))
                or not all(isinstance(v, (bool, np.bool_)) for v in (y, alert, override))
                or not 0 <= pos < SIZE or not 0 <= tick <= 5
                or not 0 <= failed <= calls <= min(before, 2, tick + 1) or before > budget
                or type(loss) is bool or not isinstance(loss, (float, int, np.floating, np.integer))
                or not isfinite(loss) or loss < 0):
            raise ValueError(f"Invalid record {i}")

        place = day, fleet, pos
        if ships.setdefault(place, ship) != ship or places.setdefault(ship, place) != place:
            raise ValueError(f"Inconsistent fleet or repeated vessel at record {i}")
        if labels.setdefault((task, ship), y) != y:
            raise ValueError(f"Inconsistent target at record {i}")
        tasks.add(task)
        budgets.add(budget)
        policies.add(policy)
        seeds.add(seed)
        tapes.add(tape)
        idx = fleets[day].setdefault(fleet, len(fleets[day]))
        start = WIDTH * (SIZE * idx + int(pos))
        block = blocks[day, task, budget]
        key = policy, seed, tape
        if key not in block:
            block[key] = array("d")
        data = block[key]
        if start >= len(data):
            data.extend(array("d", [-1]) * (start - len(data)))
            data.extend((loss, alert, tick, calls, failed, override, before))
        elif data[start] < 0:
            data[start:start + WIDTH] = array("d", (loss, alert, tick, calls, failed, override, before))
        else:
            raise ValueError(f"Duplicate record {i}")
    if FOCAL not in policies or len(policies) < 2:
        raise ValueError("Need residual and at least one comparator")
    if (len(blocks) != len(fleets) * len(tasks) * len(budgets)
            or len(ships) != SIZE * sum(map(len, fleets.values())) or len(labels) != len(ships) * len(tasks)):
        raise ValueError("Missing day, task, budget or fleet member")
    return blocks, fleets, ships, labels, sorted(policies), sorted(seeds), sorted(tapes)


def _round(x):
    return round(float(x), 6) or 0.0


def _stats(data, y, budget):
    # Axes are matched runs, sorted fleets, positions, fields.
    loss, alert, tick, calls, failed, override, before = data.transpose(3, 0, 1, 2)
    if (np.any(before[:, :, 0] != budget)
            or np.any(before[:, :, 1:] != before[:, :, :-1] - calls[:, :, :-1])):
        raise ValueError("Invalid budget transition")
    return dict(loss=loss.mean(), fnr=(1 - alert[:, y]).mean() if y.any() else None,
                fpr=alert[:, ~y].mean() if (~y).any() else None, queries=calls.mean(),
                failures=failed.mean(), delay_minutes=10 * tick.mean(), overrides=override.mean(),
                empty=(before == 0).mean(), first_loss=loss[:, :, :4].mean(),
                last_loss=loss[:, :, 4:].mean())


def summarize(rows, *, draws=10000):
    """Return policy means and paired contrasts. Positive differences favor residual."""
    if type(draws) is not int or draws <= 0:
        raise ValueError("Need positive integer bootstrap draws")
    blocks, fleets, ships, labels, policies, seeds, tapes = _index(rows)
    runs = list(product(seeds, tapes))
    summary, paired = [], []
    intervals = defaultdict(list)
    for day, task, budget in sorted(blocks):
        names = sorted(fleets[day])
        n = len(names)
        order = [fleets[day][f] for f in names]
        y = np.array([[labels[task, ships[day, f, p]] for p in range(SIZE)] for f in names])
        block = blocks.pop((day, task, budget))
        if (len(block) != len(policies) * len(runs)
                or any(len(v) != WIDTH * SIZE * n or -1 in v for v in block.values())):
            raise ValueError(f"Unpaired runs in {day}, {task}, {budget}")
        keys = dict(day=day, task=task, budget=budget)
        stats, losses = {}, {}
        for policy in policies:
            data = np.stack([np.frombuffer(block[policy, seed, tape]).reshape(n, SIZE, WIDTH)[order]
                             for seed, tape in runs])
            stats[policy] = _stats(data, y, budget)
            losses[policy] = data[:, :, :, 0].mean(axis=2)
            mean = {k: _round(v) if v is not None else None for k, v in stats[policy].items()}
            summary.append(dict(**keys, policy=policy, fleets=n, cases=n * SIZE, positives=int(y.sum()),
                                seeds=len(seeds), tapes=len(tapes), **mean))
        for other in policies:
            if other == FOCAL:
                continue
            diff = losses[other] - losses[FOCAL]
            by_run = diff.mean(axis=1)
            pair = dict(**keys, policy=FOCAL, baseline=other, runs=len(runs), delta_loss=_round(diff.mean()),
                        loss_lo=None, loss_hi=None, loss_wins=int((by_run > 1e-12).sum()),
                        ties=int((np.abs(by_run) <= 1e-12).sum()))
            for k in ("fnr", "fpr", "queries", "last_loss"):
                value = stats[other][k]
                pair["delta_" + k] = None if value is None else _round(value - stats[FOCAL][k])
            intervals[day].append((pair, diff.mean(axis=0)))
            paired.append(pair)

    for day, columns in intervals.items():
        # Draw whole fleets after averaging matched seed/tape differences.
        # Each contrast on the same date shares the same resampling weights.
        n = len(fleets[day])
        weights = np.random.default_rng(20261229).multinomial(n, np.full(n, 1 / n), size=draws)
        matrix = np.column_stack([v for _, v in columns])
        lo, hi = np.quantile(weights @ matrix / n, [0.025, 0.975], axis=0)
        for i, (pair, _) in enumerate(columns):
            pair.update(loss_lo=_round(lo[i]), loss_hi=_round(hi[i]))
    return summary, paired


def report(rows, directory, *, draws=10000):
    """Save summary.csv and paired.csv. Unobserved classes have empty rate cells."""
    directory = Path(directory)
    files = [directory / name for name in ("summary.csv", "paired.csv")]
    for path in files:
        if path.exists():
            raise FileExistsError(path)
    tables = summarize(rows, draws=draws)
    directory.mkdir(parents=True, exist_ok=True)
    for path, records in zip(files, tables):
        with path.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    return tables
