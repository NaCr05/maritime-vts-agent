"""Paired UTC-day comparisons and query-by-stopping factorial contrasts."""
from itertools import product

import numpy as np

from ..scheduling import metrics as prior
from ..scheduling.train import PROFILES, TASKS

POLICIES = ("old", "ce", "np", "greedy", "query", "stop", "joint", "guard")
PAIRS = tuple((a, "np") for a in POLICIES if a != "np") + (
    ("np", "old"), ("np", "ce"), ("joint", "query"), ("joint", "stop"))
DRAWS, BOOTSTRAP_SEED = prior.DRAWS, prior.BOOTSTRAP_SEED
TARGET, FIELDS, LIMITS = prior.TARGET, prior.FIELDS, prior.LIMITS
fraction, paired, passes = prior.fraction, prior.paired, prior.passes
SUPPORT = ("n", "positive", "full_n", "full_positive", "quota")


def factorial(query, stop, joint, baseline, draws=DRAWS):
    """Estimate two average main effects and the difference of differences.

    All four arms use the NP classifier. Arrays have axes UTC day, paired
    seed/tape, numerator/denominator, endpoint. Each draw resamples whole
    days jointly across all four arms, including their support counts.
    """
    if (baseline.ndim != 4 or baseline.shape[2:] != (2, len(FIELDS))
            or min(baseline.shape[:2]) == 0 or draws <= 0):
        raise ValueError("Expected complete day and trial axes with positive draws")
    den = baseline[:, :, 1]
    if np.any(den <= 0):
        raise ValueError("Empty endpoint support")
    for arm in (baseline, query, stop, joint):
        if (arm.shape != baseline.shape or not np.isfinite(arm).all()
                or not np.array_equal(arm[:, :, 1], den)
                or not np.array_equal(arm[:, :, 0, -1], baseline[:, :, 0, -1])):
            raise ValueError("Unequal factorial supports or paid calls")

    weights = prior.bootstrap(len(den), draws)
    daily = den.sum(1)
    resampled = weights @ daily

    def estimate(difference):
        num = difference.sum(1)
        delta = prior.fields(num.sum(0) / daily.sum(0))
        distribution = (weights @ num) / resampled
        ci = np.quantile(distribution, [.025, .975], axis=0)
        return dict(delta=delta, ci95=prior.fields(ci.T))

    q, s, j, b = (arm[:, :, 0] for arm in (query, stop, joint, baseline))
    return dict(query=estimate(((q - b) + (j - s)) / 2),
                stop=estimate(((s - b) + (j - q)) / 2),
                interaction=estimate((j - s) - (q - b)))


def summarize(rows, days, seeds, tapes, choices, draws=DRAWS):
    """Require a complete matched grid and retain each date's support once."""
    days, seeds, tapes = tuple(days), tuple(seeds), tuple(tapes)
    if draws <= 0 or any(not a or len(set(a)) != len(a) for a in (days, seeds, tapes)):
        raise ValueError("Expected distinct nonempty axes with positive draws")
    index = {(r["task"], r["profile"], r["day"], r["seed"], r["tape"], r["policy"]): r for r in rows}
    expected = set(product(TASKS, PROFILES, days, seeds, tapes, POLICIES))
    if len(rows) != len(index) or set(index) != expected:
        raise ValueError("Missing, duplicate or unexpected schedules")

    panels = []
    for task, profile in product(TASKS, PROFILES):
        daily, arrays, summary = [], {}, {}
        for day in days:
            ref = index[task, profile, day, seeds[0], tapes[0], "np"]
            support = {k: ref[k] for k in SUPPORT}
            if ref["quota"] != ref["full_n"] // PROFILES[profile]:
                raise ValueError("Unexpected daily query quota")
            for seed, tape, name in product(seeds, tapes, POLICIES):
                row = index[task, profile, day, seed, tape, name]
                if any(row[k] != support[k] for k in SUPPORT):
                    raise ValueError("Unpaired daily support")
            daily.append(dict(day=day, **support))
        for name in POLICIES:
            arm = np.array([[fraction(index[task, profile, d, seed, tape, name])
                             for seed, tape in product(seeds, tapes)] for d in days])
            arrays[name] = arm
            num, den = arm.sum((0, 1))
            summary[name] = prior.fields(num / den)
        contrasts = factorial(arrays["query"], arrays["stop"], arrays["joint"], arrays["np"], draws)
        comparisons = [dict(candidate=a, control=b, **paired(arrays[a], arrays[b], draws))
                       for a, b in PAIRS]
        panels.append(dict(task=task, profile=profile, groups=len(days) * len(seeds) * len(tapes),
                           accepted=sum(choices[task, profile, seed] for seed in seeds),
                           daily=daily, summary=summary, comparisons=comparisons, factorial=contrasts,
                           **{k: sum(r[k] for r in daily) for k in SUPPORT}))
    return dict(target=TARGET, draws=draws, panels=panels)
