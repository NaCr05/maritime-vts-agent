"""Matched losses, miss rates and feasibility for constrained world policies."""
import csv
from itertools import groupby, product
from operator import itemgetter
from pathlib import Path

import numpy as np

from ..concurrent.metrics import PANEL, _read_panel, _round
from .limits import LIMITS

FOCAL = "world_crl"
POLICIES = {"risk_sl", "priority_sl", "risk_voi", "residual", "world", "exogenous", "myopic", FOCAL}
BOOTSTRAP_SEED = 20261231


def _bounds(diff, zone, weights):
    """Average paired runs per ship, then resample complete geographic zones.

    For misses, diff and zone contain only positive vessels. A sampled zone
    with no positives contributes zero to both numerator and denominator.
    """
    n = weights.shape[1]
    counts = weights @ np.bincount(zone, minlength=n)
    keep = counts > 0
    if not keep.any():
        return [(None, None)] * len(diff)
    totals = np.column_stack([np.bincount(zone, weights=row, minlength=n)
                              for row in diff.mean(axis=1)])
    samples = (weights @ totals)[keep] / counts[keep, None]
    return np.quantile(samples, (0.025, 0.975), axis=0).T


def _panel(keys, block, manifest, grid, draws, summary, paired):
    policies, seeds, tapes = grid
    runs = list(product(seeds, tapes))
    focus = policies.index(FOCAL)
    ships = sorted(manifest)
    y = np.array([manifest[s][2] for s in ships], dtype=bool)
    zones, zone = np.unique([manifest[s][0] for s in ships], return_inverse=True)
    n = len(zones)
    # Axes after transpose are field, policy, run and matched vessel.
    data = np.array([[[block[p, seed, tape][s] for s in ships] for seed, tape in runs]
                     for p in policies], dtype=float)
    loss, alert, tick, queries, failures, peak, _, _ = data.transpose(3, 0, 1, 2)
    if np.any(peak > np.bincount(zone)[zone]):
        raise ValueError("Peak concurrency exceeds zone size")
    delay = 10 * tick
    missed = 1 - alert[:, :, y]
    negative = alert[:, :, ~y]
    caps = LIMITS[keys["task"]] if keys["profile"] != "open" else (None, None, None)
    limited = caps[0] is not None and negative.shape[2] > 0
    if limited:
        # Compare unrounded rates separately for the pooled panel and each run.
        fpr_cap, delay_cap, query_cap = caps
        feasible = ((negative.mean(axis=(1, 2)) <= fpr_cap)
                    & (delay.mean(axis=(1, 2)) <= delay_cap)
                    & (queries.mean(axis=(1, 2)) <= query_cap))
        by_run = ((negative.mean(axis=2) <= fpr_cap) & (delay.mean(axis=2) <= delay_cap)
                  & (queries.mean(axis=2) <= query_cap))

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    delta = loss - loss[focus]
    loss_bounds = _bounds(delta, zone, weights)
    if y.any():
        fn_delta = missed - missed[focus]
        fn_bounds = _bounds(fn_delta, zone[y], weights)
    for i, policy in enumerate(policies):
        summary.append(dict(
            **keys, policy=policy, zones=n, cases=len(ships), positives=int(y.sum()),
            seeds=len(seeds), tapes=len(tapes), loss=_round(loss[i].mean()),
            fnr=_round(missed[i].mean()) if y.any() else None,
            fpr=_round(negative[i].mean()) if (~y).any() else None,
            queries=_round(queries[i].mean()), failures=_round(failures[i].mean()),
            delay_minutes=_round(delay[i].mean()), query_cost=_round(0.03 * queries[i].mean()),
            fpr_cap=caps[0], delay_cap=caps[1], query_cap=caps[2],
            feasible=int(feasible[i]) if limited else None,
            feasible_runs=int(by_run[i].sum()) if limited else None))
        if i == focus:
            continue
        losses = delta[i].mean(axis=1)
        wins = losses > 1e-12
        lo, hi = loss_bounds[i]
        pair = dict(**keys, policy=FOCAL, baseline=policy, runs=len(runs),
                    delta_loss=_round(delta[i].mean()), loss_lo=_round(lo), loss_hi=_round(hi),
                    loss_wins=int(wins.sum()), ties=int((abs(losses) <= 1e-12).sum()),
                    delta_fnr=None, fnr_lo=None, fnr_hi=None, fnr_wins=None,
                    delta_fpr=_round(negative[i].mean() - negative[focus].mean()) if (~y).any() else None,
                    delta_queries=_round(queries[i].mean() - queries[focus].mean()),
                    delta_delay_minutes=_round(delay[i].mean() - delay[focus].mean()), joint_wins=None)
        if y.any():
            fewer_misses = fn_delta[i].sum(axis=1) > 0
            lo, hi = fn_bounds[i]
            pair.update(delta_fnr=_round(fn_delta[i].mean()), fnr_lo=_round(lo), fnr_hi=_round(hi),
                        fnr_wins=int(fewer_misses.sum()))
            if limited:
                pair["joint_wins"] = int((wins & fewer_misses & by_run[focus]).sum())
        paired.append(pair)


def summarize(rows, *, draws=10000):
    """Process contiguous day/task/profile panels without retaining replay logs."""
    if type(draws) is not int or draws < 1:
        raise ValueError("Need positive integer bootstrap draws")
    summary, paired = [], []
    panels, rosters, labels = set(), {}, {}
    expected = None
    try:
        for key, records in groupby(rows, PANEL):
            day, task, profile = key
            if (not isinstance(day, str) or not day or task not in LIMITS
                    or profile not in ("tight", "medium", "open") or key in panels):
                raise ValueError("Invalid or non-contiguous panel")
            panels.add(key)
            block, manifest, grid = _read_panel(records)
            roster = {s: v[:2] for s, v in manifest.items()}
            truth = {s: v[2] for s, v in manifest.items()}
            if (set(grid[0]) != POLICIES or (expected is not None and expected != grid)
                    or rosters.setdefault(day, roster) != roster
                    or labels.setdefault((day, task), truth) != truth):
                raise ValueError("Inconsistent ships, targets or policy runs")
            expected = grid
            keys = dict(day=day, task=task, profile=profile)
            _panel(keys, block, manifest, grid, draws, summary, paired)
            del block
    except (KeyError, TypeError) as exc:
        raise ValueError("Incomplete world replay record") from exc
    if (not panels or len(panels) != len(rosters) * len({p[1] for p in panels}) * len({p[2] for p in panels})
            or len(set().union(*rosters.values())) != sum(map(len, rosters.values()))):
        raise ValueError("Incomplete panels or repeated ship across days")
    summary.sort(key=itemgetter("day", "task", "profile", "policy"))
    paired.sort(key=itemgetter("day", "task", "profile", "baseline"))
    return summary, paired


def report(rows, directory, *, draws=10000):
    """Write summaries and baseline-minus-world_crl contrasts to fresh CSVs."""
    directory = Path(directory)
    paths = [directory / name for name in ("summary.csv", "paired.csv")]
    for path in paths:
        if path.exists():
            raise FileExistsError(path)
    tables = summarize(rows, draws=draws)
    directory.mkdir(parents=True, exist_ok=True)
    for path, records in zip(paths, tables):
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    return tables
