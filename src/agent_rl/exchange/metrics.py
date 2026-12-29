"""Paired zone bootstrap for simultaneous gains in recall and false alarms."""
from collections import defaultdict
import csv
from itertools import groupby, product
from math import isfinite
from operator import itemgetter
from pathlib import Path

import numpy as np

from ..concurrent.metrics import PANEL, _round
from ..cvar.metrics import cvar90
from ..deadline.metrics import _constraints
from ..world.limits import LIMITS
from ..world.metrics import _bounds

FOCAL = "exchange"
REFERENCE = "joint"
POLICIES = ("risk_sl", "task_cvar", "deadline", REFERENCE, "fixed_order",
            "linear", "myopic", "imitation", FOCAL)
BOOTSTRAP_SEED = 20270131


def _read_panel(rows):
    """Index a complete panel without the older benchmark's required residual policy."""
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
                or not 7 <= arrival <= 137 or not 0 <= tick <= 5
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
    if (set(policies) != set(POLICIES)
            or len(block) != len(policies) * len(seeds) * len(tapes)
            or any(len(run) != len(manifest) for run in block.values())):
        raise ValueError("Unpaired policies, runs or vessels")
    return block, manifest, (policies, seeds, tapes)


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
    ref = policies.index(REFERENCE)
    flags = _constraints(caps, negative, delay, queries, missed, tail, ref, ref)

    # All five contrasts share the same zone draws. FNR and FPR have their
    # own denominators, counting positives and negatives in each draw.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    loss_diff = loss - loss[focus]
    delay_diff = delay - delay[focus]
    query_diff = queries - queries[focus]
    loss_bounds = _bounds(loss_diff, zone, weights)
    delay_bounds = _bounds(delay_diff, zone, weights)
    query_bounds = _bounds(query_diff, zone, weights)
    if y.any():
        fn_diff = missed - missed[focus]
        fn_bounds = _bounds(fn_diff, zone[y], weights)
    if (~y).any():
        fp_diff = negative - negative[focus]
        fp_bounds = _bounds(fp_diff, zone[~y], weights)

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
        minutes = delay_diff[i].sum(axis=1)
        calls = query_diff[i].sum(axis=1)
        lo, hi = loss_bounds[i]
        d_lo, d_hi = delay_bounds[i]
        q_lo, q_hi = query_bounds[i]
        pair = dict(**keys, policy=FOCAL, baseline=policy, runs=len(runs),
                    delta_loss=_round(losses.mean()), loss_lo=_round(lo), loss_hi=_round(hi),
                    loss_wins=int(wins.sum()), ties=int((abs(losses) <= 1e-12).sum()),
                    delta_fnr=None, fnr_lo=None, fnr_hi=None, fnr_wins=None,
                    delta_fpr=None, fpr_lo=None, fpr_hi=None, fpr_wins=None,
                    delta_queries=_round(query_diff[i].mean()),
                    delta_delay_minutes=_round(delay_diff[i].mean()), joint_wins=None,
                    delta_cvar=_round((tail[i] - tail[focus]).mean()),
                    delay_lo=_round(d_lo), delay_hi=_round(d_hi), delay_wins=int((minutes > 0).sum()),
                    query_lo=_round(q_lo), query_hi=_round(q_hi), query_wins=int((calls > 0).sum()))
        if y.any():
            fewer_misses = fn_diff[i].sum(axis=1) > 0
            lo, hi = fn_bounds[i]
            pair.update(delta_fnr=_round(fn_diff[i].mean()), fnr_lo=_round(lo), fnr_hi=_round(hi),
                        fnr_wins=int(fewer_misses.sum()))
        if (~y).any():
            fewer_false = fp_diff[i].sum(axis=1) > 0
            lo, hi = fp_bounds[i]
            pair.update(delta_fpr=_round(fp_diff[i].mean()), fpr_lo=_round(lo), fpr_hi=_round(hi),
                        fpr_wins=int(fewer_false.sum()))
        if flags["safe_runs"] is not None:
            # Both rates must fall on the same safe run. Costs may tie.
            protected = (losses >= -1e-12) & (minutes >= 0) & (calls >= 0)
            joint = flags["safe_runs"][focus] & protected & fewer_misses & fewer_false
            pair["joint_wins"] = int(joint.sum())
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
            if ((expected is not None and expected != grid)
                    or rosters.setdefault(day, roster) != roster
                    or labels.setdefault((day, task), truth) != truth):
                raise ValueError("Inconsistent ships, targets or policy runs")
            expected = grid
            keys = dict(day=day, task=task, profile=profile)
            _panel(keys, block, manifest, grid, draws, summary, paired)
            del block
    except (KeyError, TypeError) as exc:
        raise ValueError("Incomplete exchange replay record") from exc
    if (not panels or len(panels) != len(rosters) * len({p[1] for p in panels}) * len({p[2] for p in panels})
            or len(set().union(*rosters.values())) != sum(map(len, rosters.values()))):
        raise ValueError("Incomplete panels or repeated ship across days")
    summary.sort(key=itemgetter("day", "task", "profile", "policy"))
    paired.sort(key=itemgetter("day", "task", "profile", "baseline"))
    return summary, paired


def report(rows, directory, *, draws=10000):
    """Write summaries and baseline-minus-exchange contrasts to fresh CSVs."""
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
