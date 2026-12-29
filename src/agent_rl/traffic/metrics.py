"""Compare decisions on unseen vessels at identical whole-fleet query spend."""
from itertools import product
from math import isfinite
from numbers import Real

import numpy as np

from ..preference.metrics import BOOTSTRAP_SEED, KEY, _integer, _rates
from ..stream.env import BUDGET, DEADLINE

FIELDS = ("fnr", "fpr", "delay_minutes", "loss", "queries", "failures", "active_share",
          "scored_queries", "full_fnr", "full_fpr", "full_delay_minutes")
SUPPORT = ("n", "positive", "full_n", "full_positive", "quota")
COUNTS = (*SUPPORT, "miss", "false_alarm", "ticks", "full_miss", "full_false_alarm",
          "full_ticks", "full_positive_ticks", "queries", "failures", "active", "scored_queries")


def _check_part(n, pos, missed, false, ticks, calls):
    """Bound wait ticks belonging to positives in one disjoint subset."""
    if (not 0 <= missed <= pos or not 0 <= false <= n - pos or not 0 <= ticks <= DEADLINE * n
            or not 0 <= calls <= min(BUDGET * n, n + ticks)):
        raise ValueError("Impossible class, wait or query totals in a vessel subset")
    return max(0, ticks - DEADLINE * (n - pos)), min(ticks, DEADLINE * pos)


def _validate(row):
    if not all(_integer(row.get(k)) for k in COUNTS):
        raise ValueError("Expected nonnegative integer traffic counts")
    r = {k: int(row[k]) for k in COUNTS}
    loss = row.get("loss")
    if (not r["full_n"] or r["queries"] != r["quota"]
            or max(r["active"], r["failures"]) > r["queries"]
            or isinstance(loss, bool) or not isinstance(loss, Real) or not isfinite(loss) or loss < 0):
        raise ValueError("Invalid loss, fleet or query quota")
    # Validate the scored and background ships separately, including the number
    # of decisions and purchases left after removing the scored subset.
    small = ("n", "positive", "miss", "false_alarm", "ticks", "scored_queries")
    whole = ("full_n", "full_positive", "full_miss", "full_false_alarm", "full_ticks", "queries")
    low, high = _check_part(*(r[k] for k in small))
    lo, hi = _check_part(*(r[a] - r[b] for a, b in zip(whole, small, strict=True)))
    if not low + lo <= r["full_positive_ticks"] <= high + hi:
        raise ValueError("Inconsistent positive waits")
    return tuple(r[k] for k in SUPPORT), (
        r["miss"], r["false_alarm"], 10 * r["ticks"], float(loss), r["queries"], r["failures"],
        r["active"], r["scored_queries"], r["full_miss"], r["full_false_alarm"], 10 * r["full_ticks"])


def _index(rows, dimensions):
    expected = set(product(*dimensions))
    support, outcomes = {}, {}
    try:
        for row in rows:
            key = KEY(row)
            if not _integer(key[4]) or not _integer(key[5]) or key not in expected:
                raise ValueError(f"Unexpected or repeated run {key}")
            expected.remove(key)
            base, counts = _validate(row)
            if support.setdefault(key[:3], base) != base:
                raise ValueError(f"Unmatched classes, vessels or quota for {key[:3]}")
            outcomes[key] = counts
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid traffic record") from exc
    if expected:
        raise ValueError(f"Missing {len(expected)} runs")
    return support, outcomes


def _values(values):
    return {k: float(v) if np.isfinite(v) else None for k, v in zip(FIELDS, values, strict=True)}


def _joint(delta):
    # Undefined rates are NaNs internally and can never establish a strict gain.
    return ((delta[..., :3] < 0).all(axis=-1)
            & (delta[..., 3] <= 0) & (delta[..., 4] == 0))


def _wins(delta):
    result = {k: int((col < 0).sum()) for k, col in zip(FIELDS, delta.T, strict=True)}
    return dict(result, joint=int(_joint(delta).sum()))


def _contrast(diff, den, weights, sampled_den):
    """Pool paired count differences. Keep loss at its original precision."""
    days, runs, _ = diff.shape
    daily = diff.sum(axis=1)
    point = _rates(daily.sum(axis=0), den.sum(axis=0) * runs)
    day_wins = _wins(_rates(daily, den * runs))
    run_wins = _wins(_rates(diff.sum(axis=0), den.sum(axis=0)))
    samples = _rates(weights @ daily, sampled_den)
    bounds = np.full((2, len(FIELDS)), np.nan)
    for j, col in enumerate(samples.T):
        valid = col[np.isfinite(col)]
        if valid.size:
            bounds[:, j] = np.quantile(valid, [.025, .975])
    lo, hi = map(_values, bounds)
    stable = (_joint(point) and _joint(bounds[1])
              and day_wins["joint"] == days and run_wins["joint"] == runs)
    return dict(delta=_values(point), ci95={k: [lo[k], hi[k]] for k in FIELDS},
                day_wins=day_wins, run_wins=run_wins, joint_groups=int(_joint(diff).sum()),
                stable=bool(stable))


def summarize(rows, days, tasks, profiles, seeds, tapes, policies, draws=10000):
    """Use the last policy as focal. Resample whole UTC days across all paired runs."""
    days, tasks, profiles, policies, seeds, tapes = dimensions = tuple(
        tuple(d) for d in (days, tasks, profiles, policies, seeds, tapes))
    if (not _integer(draws) or draws < 1 or len(policies) < 2
            or not all(isinstance(v, str) and v for d in dimensions[:4] for v in d)
            or not all(_integer(v) for d in dimensions[4:] for v in d)
            or any(not d or len(d) != len(set(d)) for d in dimensions)):
        raise ValueError("Need distinct nonempty dimensions, a baseline and positive draws")
    support, outcomes = _index(rows, dimensions)
    runs = tuple(product(seeds, tapes))
    nd, nr = len(days), len(runs)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = rng.multinomial(nd, np.full(nd, 1 / nd), size=int(draws))
    panels = []
    for task, profile in product(tasks, profiles):
        bases = [support[d, task, profile] for d in days]
        den = np.array([(n_pos, n - n_pos, n, all_n, all_n, all_n, quota, n,
                         all_pos, all_n - all_pos, all_n)
                        for n, n_pos, all_n, all_pos, quota in bases], dtype=float)
        sampled_den = (weights @ den) * nr
        totals = np.array([[[outcomes[d, task, profile, name, seed, tape] for seed, tape in runs]
                            for d in days] for name in policies], dtype=float)
        rates = _rates(totals.sum(axis=2), den * nr)
        pooled = _rates(totals.sum(axis=(1, 2)), den.sum(axis=0) * nr)
        daily = [dict(day=d, **dict(zip(SUPPORT, bases[j], strict=True)), summary={
            name: _values(rates[i, j]) for i, name in enumerate(policies)}) for j, d in enumerate(days)]
        summary = {name: _values(pooled[i]) for i, name in enumerate(policies)}
        paired = {name: _contrast(totals[-1] - totals[i], den, weights, sampled_den)
                  for i, name in enumerate(policies[:-1])}
        counts = dict(zip(SUPPORT, map(sum, zip(*bases, strict=True)), strict=True))
        panels.append(dict(task=task, profile=profile, days=nd, runs=nr, groups=nr * nd,
                           **counts, summary=summary, paired=paired, daily=daily))

    definitions = dict(
        focal=policies[-1], draws=int(draws), bootstrap_seed=BOOTSTRAP_SEED,
        averages="Pool all seed/tape counts. Support and quota count each date once per panel.",
        denominators="FNR per positive, FPR per negative, delay (10 minutes/tick) and scored_queries "
                     "per vessel on the scored subset. The full_ rates cover all ships. Loss, queries "
                     "and failures are per fleet vessel. Zero denominators yield null.",
        active_share="Attempts where eligible ship count exceeds service count, per paid attempt. "
                     "Service times and daily fleet quotas are fixed. Allocation to scored vessels may vary.",
        difference="Focal minus control. Negative changes favor the focal policy for errors, delay and loss.",
        bootstrap="Paired UTC-day percentile intervals. Each draw pools all runs of each sampled day. "
                  "Only draws with zero denominator for a metric are omitted from its interval.",
        wins="Count strict reductions. day_wins pools runs per date, run_wins pools dates for each "
             "seed and tape, joint_groups counts individual date/seed/tape groups.",
        joint="Scored FNR, FPR and mean decision delay all lower, fleet loss per vessel no higher, "
              "and identical total fleet attempts.",
        stable="Joint criterion holds for pooled estimates, upper 95% limits, each day and each seed/tape.")
    return dict(definitions=definitions, panels=panels)
