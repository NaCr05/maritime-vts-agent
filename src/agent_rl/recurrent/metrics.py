"""Whole-day paired inference for unseen ships and the remaining traffic."""
from itertools import product

import numpy as np

from ..preference.metrics import BOOTSTRAP_SEED, _integer, _rates
from ..traffic import metrics as traffic

FIELDS = (*traffic.FIELDS, "bg_fnr", "bg_fpr", "bg_delay_minutes", "bg_queries")


def _support(base):
    n, pos, all_n, all_pos, quota = base
    bg_n, bg_pos = all_n - n, all_pos - pos
    return (pos, n - pos, n, all_n, all_n, all_n, quota, n, all_pos, all_n - all_pos, all_n,
            bg_pos, bg_n - bg_pos, bg_n, bg_n)


def _totals(counts):
    # Subtract counts before division. The traffic audit already checked the
    # two disjoint subsets, their support and the common paid quota.
    r = dict(zip(traffic.FIELDS, counts, strict=True))
    return (*counts, r["full_fnr"] - r["fnr"], r["full_fpr"] - r["fpr"],
            r["full_delay_minutes"] - r["delay_minutes"], r["queries"] - r["scored_queries"])


def _values(values):
    return {k: float(v) if np.isfinite(v) else None for k, v in zip(FIELDS, values, strict=True)}


def _wins(delta):
    """NaN comparisons are false even for a non-inferiority test."""
    cols = dict(zip(FIELDS, np.moveaxis(delta, -1, 0), strict=True))
    triple = (cols["fnr"] < 0) & (cols["fpr"] < 0) & (cols["delay_minutes"] < 0)
    protected = (cols["bg_fnr"] <= 0) & (cols["bg_fpr"] <= 0)
    joint = triple & protected & (cols["loss"] <= 0) & (cols["queries"] == 0)
    counts = {k: int((v < 0).sum()) for k, v in cols.items()}
    return dict(counts, triple=int(triple.sum()), protected=int(protected.sum()),
                joint=int(joint.sum()))


def _contrast(diff, den, weights, sampled_den):
    days, runs, _ = diff.shape
    daily = diff.sum(axis=1)
    point = _rates(daily.sum(axis=0), den.sum(axis=0) * runs)
    day_wins = _wins(_rates(daily, den * runs))
    run_wins = _wins(_rates(diff.sum(axis=0), den.sum(axis=0)))
    group_wins = _wins(_rates(diff, den[:, None, :]))
    samples = _rates(weights @ daily, sampled_den)
    bounds = np.full((2, len(FIELDS)), np.nan)
    for j, col in enumerate(samples.T):
        valid = col[np.isfinite(col)]
        if valid.size:
            bounds[:, j] = np.quantile(valid, [.025, .975])
    lo, hi = map(_values, bounds)
    pooled, upper = _wins(point), _wins(bounds[1])

    def stable(key):
        return (pooled[key] == upper[key] == 1 and day_wins[key] == days and run_wins[key] == runs)

    return dict(delta=_values(point), ci95={k: [lo[k], hi[k]] for k in FIELDS},
                day_wins=day_wins, run_wins=run_wins, group_wins=group_wins,
                joint_groups=group_wins["joint"], stable=stable("joint"),
                stable_triple=stable("triple"), stable_protected=stable("protected"),
                stable_delay=stable("delay_minutes"))


def summarize(rows, days, tasks, profiles, seeds, tapes, policies, draws=10000):
    """Use the last policy as focal. Each bootstrap draw keeps entire UTC days."""
    days, tasks, profiles, policies, seeds, tapes = dimensions = tuple(
        tuple(d) for d in (days, tasks, profiles, policies, seeds, tapes))
    if (not _integer(draws) or draws < 1 or len(policies) < 2
            or not all(isinstance(v, str) and v for d in dimensions[:4] for v in d)
            or not all(_integer(v) for d in dimensions[4:] for v in d)
            or any(not d or len(d) != len(set(d)) for d in dimensions)):
        raise ValueError("Need distinct nonempty dimensions, a baseline and positive draws")
    support, outcomes = traffic._index(rows, dimensions)
    runs = tuple(product(seeds, tapes))
    nd, nr = len(days), len(runs)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = rng.multinomial(nd, np.full(nd, 1 / nd), size=int(draws))
    panels = []
    for task, profile in product(tasks, profiles):
        bases = [support[d, task, profile] for d in days]
        den = np.array([_support(base) for base in bases], dtype=float)
        sampled_den = (weights @ den) * nr
        totals = np.array([[[_totals(outcomes[d, task, profile, name, seed, tape])
                             for seed, tape in runs] for d in days] for name in policies], dtype=float)
        rates = _rates(totals.sum(axis=2), den * nr)
        pooled = _rates(totals.sum(axis=(1, 2)), den.sum(axis=0) * nr)
        daily = [dict(day=d, **dict(zip(traffic.SUPPORT, bases[j], strict=True)), summary={
            name: _values(rates[i, j]) for i, name in enumerate(policies)}) for j, d in enumerate(days)]
        summary = {name: _values(pooled[i]) for i, name in enumerate(policies)}
        paired = {name: _contrast(totals[-1] - totals[i], den, weights, sampled_den)
                  for i, name in enumerate(policies[:-1])}
        counts = dict(zip(traffic.SUPPORT, map(sum, zip(*bases, strict=True)), strict=True))
        panels.append(dict(task=task, profile=profile, days=nd, runs=nr, groups=nr * nd,
                           **counts, summary=summary, paired=paired, daily=daily))

    definitions = dict(
        focal=policies[-1], draws=int(draws), bootstrap_seed=BOOTSTRAP_SEED,
        averages="Pool counts across dates and seed/tape replicates. Support and quota count dates once.",
        denominators="FNR per positive, FPR per negative, delay (10 minutes/tick) and queries per ship. "
                     "Unprefixed error and delay rates plus scored_queries use scored ships. bg_ uses "
                     "fleet minus scored counts. full_ plus loss, queries and failures use all ships. "
                     "Zero denominators yield null and cannot satisfy the corresponding comparison.",
        active_share="Paid attempts with more eligible ships than service slots, divided by all attempts.",
        difference="Focal minus control. Compare loss and paid calls on the whole fleet.",
        bootstrap="UTC-day paired percentile intervals. Each replicate pools all runs of sampled days. "
                  "Omit zero-denominator replicates only for the affected metric.",
        wins="day_wins pools all runs for each date, run_wins pools dates for each seed/tape and "
             "group_wins counts individual groups. Individual fields count strict reductions.",
        triple="Strict reductions in scored FNR, FPR and delay.",
        protected="Neither background FNR nor background FPR increases. Ties count.",
        joint="Both triple and protected, with fleet loss no higher and equal service spend.",
        stable="Pass in pooled estimates, upper 95% limits, every day and every seed/tape. "
               "Apply the same rule separately to delay, triple and protected.")
    return dict(definitions=definitions, panels=panels)
