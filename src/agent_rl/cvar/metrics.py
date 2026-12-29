"""Paired, zone-clustered comparisons for tail risk and missed-alert protection."""
import csv
from itertools import groupby, product
from operator import itemgetter
from pathlib import Path

import numpy as np

from ..concurrent.metrics import PANEL, _read_panel, _round
from ..world.limits import LIMITS
from ..world.metrics import _bounds

FOCAL = "task_cvar"
REFERENCE = "residual"
POLICIES = ("risk_sl", "priority_sl", REFERENCE, "world_crl", "mean_rl",
            "no_guard", "myopic", "load_only", FOCAL)
BOOTSTRAP_SEED = 20270111


def cvar90(loss):
    """Mean of the worst 10% of vessel losses, separately along each last axis.

    A whole observation carries ten units of probability mass and the tail
    contains exactly n units. This also handles ties and panels below ten ships.
    """
    x = np.asarray(loss, dtype=float)
    if not x.ndim or not x.shape[-1] or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Need nonempty finite nonnegative losses")
    descending = np.sort(x, axis=-1)[..., ::-1]
    n = x.shape[-1]
    whole, remainder = divmod(n, 10)
    return (10 * descending[..., :whole].sum(axis=-1) + remainder * descending[..., whole]) / n


def _constraints(caps, negative, delay, queries, missed, tail, ref):
    """Evaluate pooled means and matched runs separately, before CSV rounding."""
    feasible = feasible_runs = guard = guard_runs = safe = safe_runs = None
    if caps[0] is not None:
        if negative.shape[-1]:
            feasible = ((negative.mean(axis=(1, 2)) <= caps[0])
                        & (delay.mean(axis=(1, 2)) <= caps[1])
                        & (queries.mean(axis=(1, 2)) <= caps[2]))
            feasible_runs = ((negative.mean(axis=2) <= caps[0])
                             & (delay.mean(axis=2) <= caps[1])
                             & (queries.mean(axis=2) <= caps[2]))
        if missed.shape[-1]:
            # Identical positives in every policy and run allow integer comparisons.
            counts = missed.sum(axis=2)
            guard = counts.sum(axis=1) <= counts[ref].sum()
            guard_runs = counts <= counts[ref]
        if feasible is not None and guard is not None:
            # Ignore only floating point noise when empirical tails tie.
            safe = feasible & guard & (tail.mean(axis=1) <= tail[ref].mean() + 1e-12)
            safe_runs = feasible_runs & guard_runs & (tail <= tail[ref] + 1e-12)
    return dict(feasible=feasible, feasible_runs=feasible_runs, guard=guard,
                guard_runs=guard_runs, safe=safe, safe_runs=safe_runs)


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
    missed, negative = 1 - alert[:, :, y], alert[:, :, ~y]
    tail = cvar90(loss)
    caps = LIMITS[keys["task"]] if keys["profile"] != "open" else (None, None, None)
    flags = _constraints(caps, negative, delay, queries, missed, tail, policies.index(REFERENCE))

    # The same zone draws are used for all three contrasts. FNR resamples only
    # positives, so zones without positives do not inflate its denominator.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    loss_diff = loss - loss[focus]
    delay_diff = delay - delay[focus]
    loss_bounds = _bounds(loss_diff, zone, weights)
    delay_bounds = _bounds(delay_diff, zone, weights)
    if y.any():
        fn_diff = missed - missed[focus]
        fn_bounds = _bounds(fn_diff, zone[y], weights)

    for i, policy in enumerate(policies):
        summary.append(dict(
            **keys, policy=policy, zones=n, cases=len(ships), positives=int(y.sum()),
            seeds=len(seeds), tapes=len(tapes), loss=_round(loss[i].mean()),
            fnr=_round(missed[i].mean()) if y.any() else None,
            fpr=_round(negative[i].mean()) if (~y).any() else None,
            queries=_round(queries[i].mean()), failures=_round(failures[i].mean()),
            delay_minutes=_round(delay[i].mean()), query_cost=_round(0.03 * queries[i].mean()),
            fpr_cap=caps[0], delay_cap=caps[1], query_cap=caps[2],
            cvar=_round(tail[i].mean()),
            **{key: None if value is None else int(value[i].sum()) for key, value in flags.items()}))
        if i == focus:
            continue
        losses = loss_diff[i].mean(axis=1)
        wins = losses > 1e-12
        earlier = delay_diff[i].sum(axis=1) > 0
        lo, hi = loss_bounds[i]
        d_lo, d_hi = delay_bounds[i]
        pair = dict(**keys, policy=FOCAL, baseline=policy, runs=len(runs),
                    delta_loss=_round(losses.mean()), loss_lo=_round(lo), loss_hi=_round(hi),
                    loss_wins=int(wins.sum()), ties=int((abs(losses) <= 1e-12).sum()),
                    delta_fnr=None, fnr_lo=None, fnr_hi=None, fnr_wins=None,
                    delta_fpr=_round(negative[i].mean() - negative[focus].mean()) if (~y).any() else None,
                    delta_queries=_round(queries[i].mean() - queries[focus].mean()),
                    delta_delay_minutes=_round(delay_diff[i].mean()), joint_wins=None,
                    delta_cvar=_round((tail[i] - tail[focus]).mean()),
                    delay_lo=_round(d_lo), delay_hi=_round(d_hi), delay_wins=int(earlier.sum()))
        if y.any():
            fewer_misses = fn_diff[i].sum(axis=1) > 0
            lo, hi = fn_bounds[i]
            pair.update(delta_fnr=_round(fn_diff[i].mean()), fnr_lo=_round(lo), fnr_hi=_round(hi),
                        fnr_wins=int(fewer_misses.sum()))
            if flags["safe_runs"] is not None:
                pair["joint_wins"] = int((wins & fewer_misses & earlier & flags["safe_runs"][focus]).sum())
        paired.append(pair)


def summarize(rows, *, draws=10000):
    """Check the comparison grid, retaining one day/task/profile block at a time."""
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
            if (set(grid[0]) != set(POLICIES) or (expected is not None and expected != grid)
                    or rosters.setdefault(day, roster) != roster
                    or labels.setdefault((day, task), truth) != truth):
                raise ValueError("Inconsistent ships, targets or policy runs")
            expected = grid
            keys = dict(day=day, task=task, profile=profile)
            _panel(keys, block, manifest, grid, draws, summary, paired)
            del block
    except (KeyError, TypeError) as exc:
        raise ValueError("Incomplete CVaR replay record") from exc
    if (not panels or len(panels) != len(rosters) * len({p[1] for p in panels}) * len({p[2] for p in panels})
            or len(set().union(*rosters.values())) != sum(map(len, rosters.values()))):
        raise ValueError("Incomplete panels or repeated ship across days")
    summary.sort(key=itemgetter("day", "task", "profile", "policy"))
    paired.sort(key=itemgetter("day", "task", "profile", "baseline"))
    return summary, paired


def report(rows, directory, *, draws=10000):
    """Write summaries and baseline-minus-task_cvar contrasts to fresh CSVs."""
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
