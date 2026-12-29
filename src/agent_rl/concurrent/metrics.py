"""Paired comparisons for vessels competing for the same zone's resources."""
from collections import defaultdict
import csv
from itertools import groupby, product
from math import isfinite
from operator import itemgetter
from pathlib import Path

import numpy as np

FOCAL = "residual"
REFERENCE = "risk_sl"
PANEL = itemgetter("day", "task", "profile")
BOOTSTRAP_SEED = 20261230


def _read_panel(rows):
    """Index one contiguous panel. Policy, run and vessel order are arbitrary."""
    block = defaultdict(dict)
    manifest = {}
    for r in rows:
        policy, seed, tape = r["policy"], r["seed"], r["tape"]
        zone, vessel, arrival = r["zone"], r["vessel"], r["arrival"]
        y, alert, tick = r["target"], r["alert"], r["tick"]
        q, failures, loss = r["queries"], r["failures"], r["loss"]
        peak, denied, first = r["peak"], r["denied"], r["first_query"]
        if (not all(isinstance(v, str) and v for v in (policy, zone, vessel, r["path"]))
                or not all(type(v) is int or isinstance(v, np.integer)
                           for v in (seed, tape, arrival, tick, q, failures, peak, denied, first))
                or not isinstance(y, (bool, np.bool_)) or not isinstance(alert, (bool, np.bool_))
                or not 0 <= arrival < 144 or not 0 <= tick <= 5
                or not 0 <= failures <= q <= min(2, tick + 1)
                or (first != -1 if q == 0 else not 0 <= first <= tick + 1 - q)
                or peak < 1 or denied < 0 or type(loss) is bool
                or not isinstance(loss, (float, int, np.floating, np.integer))
                or not isfinite(loss) or loss < 0):
            raise ValueError(f"Invalid concurrent record for {vessel}")
        meta = zone, arrival, y
        if manifest.setdefault(vessel, meta) != meta:
            raise ValueError(f"Conflicting vessel metadata for {vessel}")
        run = block[policy, seed, tape]
        if vessel in run:
            raise ValueError(f"Duplicate {vessel} in {policy}, {seed}, {tape}")
        run[vessel] = loss, alert, tick, q, failures, peak, denied, first

    policies, seeds, tapes = (sorted(set(v)) for v in zip(*block))
    if (not {FOCAL, REFERENCE}.issubset(policies)
            or len(block) != len(policies) * len(seeds) * len(tapes)
            or any(len(run) != len(manifest) for run in block.values())):
        raise ValueError("Unpaired policies, runs or vessels")
    return block, manifest, (policies, seeds, tapes)


def _round(value):
    return None if value is None else round(float(value), 6) or 0.0


def _panel_stats(keys, block, manifest, grid, summary, paired, intervals):
    policies, seeds, tapes = grid
    runs = list(product(seeds, tapes))
    ships = sorted(manifest)
    y = np.array([manifest[s][2] for s in ships], dtype=bool)
    _, zone = np.unique([manifest[s][0] for s in ships], return_inverse=True)
    sizes = np.bincount(zone)
    # Both the intervention and loss comparisons are matched by seed, tape and vessel.
    reference = np.array([[block[REFERENCE, seed, tape][s][-1] for s in ships]
                          for seed, tape in runs])
    losses, stats = {}, {}
    for policy in policies:
        data = np.array([[block[policy, seed, tape][s] for s in ships]
                         for seed, tape in runs], dtype=float)
        loss, alert, tick, calls, failed, peak, denied, first = data.transpose(2, 0, 1)
        if np.any(peak > sizes[zone]):
            raise ValueError("Peak concurrency exceeds zone size")
        losses[policy] = loss.copy()
        stats[policy] = dict(
            loss=loss.mean(), fnr=(1 - alert[:, y]).mean() if y.any() else None,
            fpr=alert[:, ~y].mean() if (~y).any() else None, queries=calls.mean(),
            failures=failed.mean(), delay_minutes=10 * tick.mean(),
            concurrent=(peak >= 2).mean(), denied=denied.mean(),
            early=((first >= 0) & (first < 5)).mean(),
            proactive=((first >= 0) & ((reference < 0) | (first < reference))).mean(),
            deferred=((reference >= 0) & (first > reference)).mean(),
            skipped=((reference >= 0) & (first < 0)).mean())
        summary.append(dict(**keys, policy=policy, zones=len(sizes), cases=len(ships),
                            positives=int(y.sum()), seeds=len(seeds), tapes=len(tapes),
                            **{k: _round(v) for k, v in stats[policy].items()}))

    for other in policies:
        if other == FOCAL:
            continue
        diff = losses[other] - losses[FOCAL]
        by_run = diff.mean(axis=1)
        pair = dict(**keys, policy=FOCAL, baseline=other, runs=len(runs),
                    delta_loss=_round(diff.mean()), loss_lo=None, loss_hi=None,
                    loss_wins=int((by_run > 1e-12).sum()), ties=int((abs(by_run) <= 1e-12).sum()))
        for name in ("fnr", "fpr", "queries"):
            value = stats[other][name]
            pair["delta_" + name] = None if value is None else _round(value - stats[FOCAL][name])
        totals = np.bincount(zone, weights=diff.mean(axis=0))
        intervals.append((pair, totals))
        paired.append(pair)
    return sizes


def _intervals(columns, sizes, draws):
    """Resample complete zones. Divide each draw by its actual number of ships."""
    n = len(sizes)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    totals = np.column_stack([values for _, values in columns])
    estimates = (weights @ totals) / (weights @ sizes)[:, None]
    lo, hi = np.quantile(estimates, [0.025, 0.975], axis=0)
    for i, (pair, _) in enumerate(columns):
        pair.update(loss_lo=_round(lo[i]), loss_hi=_round(hi[i]))


def summarize(rows, *, draws=10000):
    """Consume each day/task/profile once. Positive differences favor residual."""
    if type(draws) is not int or draws <= 0:
        raise ValueError("Need positive integer bootstrap draws")
    summary, paired = [], []
    sizes, rosters, targets = {}, {}, {}
    intervals = defaultdict(list)
    panels = set()
    expected = None
    try:
        for key, group in groupby(rows, PANEL):
            if not all(isinstance(v, str) and v for v in key) or key in panels:
                raise ValueError("Missing or non-contiguous panel identifier")
            panels.add(key)
            day, task, profile = key
            block, manifest, grid = _read_panel(group)
            roster = {s: meta[:2] for s, meta in manifest.items()}
            labels = {s: meta[2] for s, meta in manifest.items()}
            if (rosters.setdefault(day, roster) != roster
                    or targets.setdefault((day, task), labels) != labels
                    or (expected is not None and expected != grid)):
                raise ValueError("Inconsistent vessels, targets or run grid")
            expected = grid
            keys = dict(day=day, task=task, profile=profile)
            sizes[day] = _panel_stats(keys, block, manifest, grid, summary, paired, intervals[day])
            del block
    except (KeyError, TypeError) as exc:
        raise ValueError("Incomplete concurrent record") from exc
    if (not panels or len(panels) != len(rosters) * len({p[1] for p in panels}) * len({p[2] for p in panels})
            or len(set().union(*rosters.values())) != sum(map(len, rosters.values()))):
        raise ValueError("Missing panels or repeated vessel across days")
    for day, columns in intervals.items():
        _intervals(columns, sizes[day], draws)
    summary.sort(key=itemgetter("day", "task", "profile", "policy"))
    paired.sort(key=itemgetter("day", "task", "profile", "baseline"))
    return summary, paired


def report(rows, directory, *, draws=10000):
    """Save paired tables. Missing class rates remain blank."""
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
