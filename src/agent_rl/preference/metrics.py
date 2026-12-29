"""Matched fleet-day estimates for a single dispatcher with a fixed query quota."""
from itertools import product
from math import isfinite
from numbers import Integral, Real
from operator import itemgetter

import numpy as np

BOOTSTRAP_SEED = 20270203
FIELDS = ("fnr", "fpr", "delay_minutes", "loss", "queries", "failures")
KEY = itemgetter("day", "task", "profile", "policy", "seed", "tape")
COUNTS = itemgetter("n", "positive", "miss", "false_alarm", "ticks", "queries", "failures", "quota")


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


def _index(rows, dimensions):
    expected = set(product(*dimensions))
    support, outcomes = {}, {}
    try:
        for row in rows:
            key = KEY(row)
            if not _integer(key[4]) or not _integer(key[5]) or key not in expected:
                raise ValueError(f"Unexpected or repeated run {key}")
            expected.remove(key)
            counts = COUNTS(row)
            if not all(map(_integer, counts)):
                raise ValueError(f"Expected nonnegative integer counts for {key}")
            n, pos, miss, false, ticks, calls, failures, quota = map(int, counts)
            loss = row["loss"]
            if (not n or miss > pos or false > n - pos or failures > calls or calls != quota
                    or isinstance(loss, bool) or not isinstance(loss, Real) or not isfinite(loss) or loss < 0):
                raise ValueError(f"Invalid totals or unspent quota for {key}")
            base = n, pos, quota
            if support.setdefault(key[:3], base) != base:
                raise ValueError(f"Unmatched cases, positives or quotas for {key[:3]}")
            outcomes[key] = miss, false, 10 * ticks, loss, calls, failures
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid fleet-day record") from exc
    if expected:
        raise ValueError(f"Missing {len(expected)} runs")
    return support, outcomes


def _rates(total, denominator):
    return np.divide(total, denominator, out=np.full(total.shape, np.nan), where=denominator > 0)


def _values(rates):
    return {name: float(v) if np.isfinite(v) else None for name, v in zip(FIELDS, rates, strict=True)}


def _joint(delta):
    """Accept tied loss and delay. Undefined class rates cannot qualify."""
    fnr, fpr, delay, loss, calls, _ = np.moveaxis(delta, -1, 0)
    return (fnr < 0) & (fpr < 0) & (delay <= 0) & (loss <= 0) & (calls == 0)


def _wins(delta):
    counts = {k: int((v < 0).sum()) for k, v in zip(FIELDS, delta.T, strict=True)}
    return dict(**counts, joint=int(_joint(delta).sum()))


def _contrast(diff, den, weights, sampled_den):
    days, runs, _ = diff.shape
    # Sum *paired differences* on the original count scale. Every sampled
    # day carries all its seeds and tapes, including days with just one class.
    # Settlement is in integer thousandths. Preserve ties across paired runs.
    diff[..., 3] = np.rint(diff[..., 3] * 1000)
    den = den.copy()
    den[:, 3] *= 1000
    sampled_den = sampled_den.copy()
    sampled_den[:, 3] *= 1000
    daily = diff.sum(axis=1)
    point = _rates(daily.sum(axis=0), den.sum(axis=0) * runs)
    by_day = _rates(daily, den * runs)
    by_run = _rates(diff.sum(axis=0), den.sum(axis=0))
    samples = _rates(weights @ daily, sampled_den)
    bounds = np.full((2, len(FIELDS)), np.nan)
    for j, column in enumerate(samples.T):
        valid = column[np.isfinite(column)]
        if valid.size:
            bounds[:, j] = np.quantile(valid, [.025, .975])
    lo, hi = map(_values, bounds)
    day_wins, run_wins = _wins(by_day), _wins(by_run)
    stable = (_joint(point) and _joint(bounds[1]) and day_wins["joint"] == days
              and run_wins["joint"] == runs)
    return dict(delta=_values(point), ci95={k: [lo[k], hi[k]] for k in FIELDS},
                day_wins=day_wins, run_wins=run_wins, stable=bool(stable))


def summarize(rows, days, tasks, profiles, seeds, tapes, policies, draws=10000):
    """Return JSON-safe micro averages and focal-minus-control day-cluster contrasts."""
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
        den = np.array([(p, n - p, n, n, n, n) for n, p, _ in bases], dtype=float)
        sampled_den = (weights @ den) * nr
        totals = np.array([[[outcomes[d, task, profile, policy, seed, tape] for seed, tape in runs]
                            for d in days] for policy in policies], dtype=float)
        daily_rates = _rates(totals.sum(axis=2), den * nr)
        pooled = _rates(totals.sum(axis=(1, 2)), den.sum(axis=0) * nr)
        daily = [dict(day=d, n=n, positive=p, quota=q, summary={
            name: _values(daily_rates[i, j]) for i, name in enumerate(policies)})
                 for j, (d, (n, p, q)) in enumerate(zip(days, bases, strict=True))]
        n, p, q = map(sum, zip(*bases))
        summary = {name: _values(pooled[i]) for i, name in enumerate(policies)}
        paired = {name: _contrast(totals[-1] - totals[i], den, weights, sampled_den)
                  for i, name in enumerate(policies[:-1])}
        panels.append(dict(task=task, profile=profile, days=nd, runs=nr, n=n, positive=p,
                           quota=q, summary=summary, paired=paired, daily=daily))

    definitions = dict(
        focal=policies[-1], draws=int(draws), bootstrap_seed=BOOTSTRAP_SEED,
        averages="Micro means. Count each day's n, positives and quota once. Rates pool all seed/tape runs.",
        denominators="FNR per positive and FPR per negative. Delay (10 minutes/tick), loss, queries "
                     "and failed attempts per case. A zero class denominator yields null.",
        difference="Focal minus baseline. Negative values favor the focal policy.",
        bootstrap="Percentile 95% intervals resample whole paired days with replacement. Recompute "
                  "each rate, omitting only draws with zero denominator for that metric.",
        wins="Strict reductions per metric. day_wins pools runs within a date. run_wins pools dates "
             "for a fixed seed and tape.",
        joint="FNR and FPR both lower, loss and mean delay no higher, identical query counts.",
        stable="Joint criterion holds for the pooled means, upper 95% limits, every day and every seed/tape.")
    return dict(definitions=definitions, panels=panels)
