"""Matched calendar-day inference for online risk control and event-driven scheduling."""
from itertools import product
from math import fsum
from operator import index as integer

import numpy as np

from ..belief.metrics import MISSES
from ..scheduling.metrics import bootstrap
from ..spatial import metrics as shared
from ..coverage.metrics import _monthly, _outcomes
from .flow import COST, DEADLINE, GRANT, FIELDS as EVENTS

TASKS, PROFILES = shared.TASKS, shared.PROFILES
TARGET, FPR_CAP, EPS = shared.TARGET, shared.FPR_CAP, shared.EPS
DRAWS, BOOTSTRAP_SEED = shared.DRAWS, shared.BOOTSTRAP_SEED
FIELDS, SUPPORT, KEYS = shared.FIELDS, shared.SUPPORT, shared.KEYS
MATCHED, REQUIRED, fraction = shared.MATCHED, shared.REQUIRED, shared.fraction
POLICIES = ("sup", "prior", "prior_rl", "static", "tick", "voi", "fixed", "query", "wait", "rl")
DETERMINISTIC = ("sup", "prior", "static", "tick", "voi")
ONE_TICK = ("sup", "prior", "prior_rl", "tick", "fixed")
PAIRS = (("rl", "voi"), ("rl", "tick"), ("rl", "fixed"), ("rl", "prior_rl"),
         ("rl", "sup"), ("rl", "query"), ("rl", "wait"), ("query", "voi"),
         ("wait", "voi"), ("voi", "static"), ("voi", "tick"), ("tick", "prior"),
         ("fixed", "tick"), ("prior_rl", "prior"), ("rl", "prior"))
INTERACTION = ("rl", "query", "wait", "voi")


def activity(row):
    arm = row["policy"]
    h1,h2,h3 = (row[f"hold{i}"] for i in range(1,4))
    full,spent = row["full_n"], row["full_ticks"]
    if (any(row[k] < 0 for k in EVENTS) or row["infeasible_flags"] > full
            or row["cut_updates"] > 136 or not full <= row["cut_sum"] < full*1_000_000
            or row["visits"] != full+h1+h2+h3 or spent != h1+h2+h3+row["slept"]
            or spent != h1+2*h2+3*h3-row["released"]
            or not row["interrupts"] <= row["released"] <= 2*row["interrupts"]
            or row["interrupts"] > h2+h3 or (arm in ONE_TICK and h2+h3)
            or (arm in ("sup","prior","prior_rl","static") and row["cut_updates"])):
        raise ValueError("Invalid event ledger")


def _check_day(rows, populations, task, profile, day, seeds, tapes):
    def run(seed, tape, arm):
        return rows["day", task, profile, day, seed, tape, arm]

    ref = run(seeds[0], tapes[0], "voi")
    counts = {k: ref[k] for k in SUPPORT}
    n, full = counts["n"], counts["full_n"]
    if counts["quota"] != full // PROFILES[profile]:
        raise ValueError("Wrong service quota")
    for key, value in ((day, (n, full)), ((day, task), (ref["positive"], ref["full_positive"]))):
        if populations.setdefault(key, value) != value:
            raise ValueError("Inconsistent population or targets")
    for seed, tape, arm in product(seeds, tapes, POLICIES):
        row = run(seed, tape, arm)
        if any(row[k] != counts[k] for k in SUPPORT):
            raise ValueError("Mismatched support")
        activity(row)
        if arm in DETERMINISTIC:
            anchor = run(seeds[0],tape,arm)
            if any(v != anchor[k] for k,v in row.items() if k != "seed"):
                raise ValueError("Seed-dependent fixed baseline")
        if arm != "sup" and (row["full_ticks"]*COST > full*GRANT[task]
                             or row["ticks"] > n*DEADLINE
                             or row["full_ticks"]-row["ticks"] > (full-n)*DEADLINE):
            raise ValueError("Exceeded watch allowance or deadline")
    return dict(day=day, **counts)


def validated(rows, days, seeds, tapes, draws):
    if draws < 1 or any(not a or len(set(a)) != len(a) for a in (days, seeds, tapes)):
        raise ValueError("Invalid study axes")
    index = {tuple(r[k] for k in KEYS): r for r in rows}
    expected = set(product(("day",), TASKS, PROFILES, days, seeds, tapes, POLICIES))
    if len(index) != len(rows) or set(index) != expected:
        raise ValueError("Missing, duplicate or unexpected runs")
    populations, support, data = {}, {}, {}
    for task, profile in product(TASKS, PROFILES):
        dates = [_check_day(index, populations, task, profile, d, seeds, tapes) for d in days]
        support[task, profile] = dates
        axes = (POLICIES, days, seeds, tapes)
        parts = np.array([fraction(index["day", task, profile, d, s, h, a])
                          for a, d, s, h in product(*axes)])
        if not all(r["positive"] for r in dates):
            # Keep the paid runs and the actual decisions. Never select positive days for ROC.
            parts[..., [FIELDS.index(k) for k in MATCHED]] = 0
        data[task, profile] = parts.reshape(*map(len, axes), 2, len(FIELDS))
    return support, data


def _summary(values):
    return {a: shared._fields(v) for a, v in zip(POLICIES, values, strict=True)}


def _contrast(values, replicas, *arms):
    indices = [POLICIES.index(a) for a in arms]

    def delta(x):
        a, b, *others = (x[i] for i in indices)
        return a-b if not others else (a-b) - (others[0]-others[1])

    return dict(delta=shared._fields(delta(values)), ci95=shared._fields(shared._bounds(delta(replicas)).T))


def _compare(rates, dates, a, b, recall, constraint):
    pair = _contrast(rates["pooled"], rates["draws"], a, b)
    pooled = shared._passes(pair["delta"], {g: r["pooled"] for g, r in recall.items()})
    worst = shared._passes({k: ci and ci[1] for k, ci in pair["ci95"].items()},
                           {g: r["ci95"] and r["ci95"][0] for g, r in recall.items()})
    checks = {k: [pooled[k], worst[k]] for k in REQUIRED}
    for axis in ("day", "trial", "group"):
        left, right = (rates[axis][POLICIES.index(p)] for p in (a, b))
        results = [_outcomes(x, y) for x, y in zip(left, right, strict=True)]
        pair[axis+"_wins"] = {k: sum(r[k] is True for r in results) for k in checks}
        pair[axis+"_valid"] = {k: sum(r[k] is not None for r in results) for k in checks}
        if axis == "day":
            pair["monthly"] = _monthly(dates, results, left)
        if axis != "group":
            for k in checks:
                checks[k].extend(r[k] for r in results)
    pair.update({"stable_"+k: shared._all(v) for k, v in checks.items()})
    return dict(pair, candidate=a, control=b, stable=pair["stable_joint"],
                stable_constrained=shared._all([pair["stable_actual"], constraint["stable"]]),
                actual_groups=pair["group_wins"]["actual"], joint_groups=pair["group_wins"]["joint"])


def _panel(task, profile, dates, arms, weights):
    daily = arms.sum((2, 3))
    replicas = shared._rates(np.einsum("kd,adtm->aktm", weights, daily))
    shape = (len(POLICIES), -1, 2, len(FIELDS))
    rates = dict(pooled=shared._rates(daily.sum(1)), day=shared._rates(daily), draws=replicas,
                 trial=shared._rates(arms.sum(1).reshape(shape)), group=shared._rates(arms.reshape(shape)))
    recall, fpr, constraints = {}, {}, {}
    for i, a in enumerate(POLICIES):
        recall[a] = {g: shared._limit(rates, i, k, True) for g, k in MISSES.items()}
        fpr[a] = {g: shared._limit(rates, i, k, False)
                  for g, k in (("new", "fixed_fpr"), ("background", "fixed_bg_fpr"))}
        absolute = [*recall[a].values(), *fpr[a].values()]
        limits = [v["pooled"] for v in absolute]
        pooled = None if None in limits else min(limits[:2]) >= TARGET-EPS and max(limits[2:]) <= FPR_CAP+EPS
        constraints[a] = dict(pooled=pooled, stable=shared._all([v["stable"] for v in absolute]))
    pairs = [_compare(rates, dates, a, b, recall[a], constraints[a]) for a, b in PAIRS]
    panel = dict(mode="day", task=task, profile=profile, daily=dates,
                 groups=rates["group"].shape[1], summary=_summary(rates["pooled"]),
                 recall=recall, fpr=fpr, constraints=constraints, comparisons=pairs,
                 matched_available=all(r["positive"] > 0 for r in dates),
                 interaction=_contrast(rates["pooled"], replicas, *INTERACTION),
                 valid_draws=shared._fields(np.isfinite(replicas[0]).sum(0)),
                 **{k: sum(d[k] for d in dates) for k in SUPPORT})
    return panel, replicas


def _breakdown(data, replicas, days, seeds, task=None):
    keys = [k for k in data if task is None or k[0] == task]

    def pooled(date=slice(None), seed=slice(None)):
        return np.mean([shared._rates(data[k][:, date][:, :, seed].sum((1, 2, 3)))
                        for k in keys], axis=0)

    values = pooled()
    draws = np.mean([replicas[k] for k in keys], axis=0)
    return dict(summary=_summary(values), valid_draws=shared._fields(np.isfinite(draws[0]).sum(0)),
                contrasts=[dict(candidate=a, control=b, **_contrast(values, draws, a, b)) for a, b in PAIRS],
                month={m: _summary(pooled(date=[i for i, d in enumerate(days) if d[:7] == m]))
                       for m in sorted({d[:7] for d in days})},
                seed={str(s): _summary(pooled(seed=[i])) for i, s in enumerate(seeds)},
                interaction=_contrast(values, draws, *INTERACTION))


def _counts(rows):
    totals = {a: {} for a in POLICIES}
    for arm in POLICIES:
        runs = [r for r in rows if r["policy"] == arm]
        for k in (*SUPPORT[:-1], "immediate", "full_immediate", "immediate_miss", "immediate_pos",
                  "queries", "scored_queries", "failures", "denied", "information", "ticks", "full_ticks", *EVENTS):
            vals = [r[k] for r in runs if k in r]
            if vals:
                if len(vals) != len(runs):
                    raise ValueError("Incomplete activity counts")
                # NumPy can return an int64 for count_nonzero. Require integer
                # counts and normalize to Python ints before the JSON writer.
                totals[arm][k] = fsum(vals) if k == "information" else sum(map(integer,vals))
    return totals


def summarize(rows, days, seeds, tapes, draws=DRAWS):
    """One UTC day bootstrap shared by all budgets, tasks, seeds, tapes and arms."""
    days, seeds, tapes = tuple(days), tuple(seeds), tuple(tapes)
    support, data = validated(rows, days, seeds, tapes, draws)
    weights = bootstrap(len(days), draws)
    panels, replicas = [], {}
    for key, arms in data.items():
        panel, replicas[key] = _panel(*key, support[key], arms, weights)
        panels.append(panel)
    macro = _breakdown(data, replicas, days, seeds)
    macro["counts"] = _counts(rows)
    macro["by_task"] = {t: _breakdown(data, replicas, days, seeds, t) for t in TASKS}
    return dict(target=TARGET, fpr_cap=FPR_CAP, draws=draws, panels=panels, breakdown=macro)
