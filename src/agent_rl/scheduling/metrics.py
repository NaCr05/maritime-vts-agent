"""Day-clustered comparisons of fixed-score schedules; no alarm feedback."""
from itertools import product

import numpy as np

from . import train as t
from .env import TARGET

DRAWS = 10_000
BOOTSTRAP_SEED = 86123
FIELDS = ("fpr", "delay_seconds", "bg_fnr", "bg_fpr", "bg_delay_seconds",
          "fixed_fnr", "fixed_fpr", "fixed_bg_fnr", "fixed_bg_fpr", "queries")
PAIRS = tuple((name, "supervised") for name in t.POLICIES if name != "supervised") + (
    ("robust", "mean"), ("robust", "myopic"), ("robust", "transfer"))
STRICT = ("fpr", "delay_seconds")
BACKGROUND = ("bg_fnr", "bg_fpr", "bg_delay_seconds", "fixed_bg_fnr", "fixed_bg_fpr")
FIXED = ("fixed_fnr", "fixed_fpr")
LIMITS = STRICT + BACKGROUND + FIXED


def fraction(r):
    """All background contributions use differences of counts, never of rates."""
    n, y = r["n"], r["positive"]
    b, z = r["full_n"] - n, r["full_positive"] - y
    den = np.array([n-y, n, z, b-z, b, y, n-y, z, b-z, n+b], float)
    if min(den) <= 0 or r["quota"] != r["queries"]:
        raise ValueError("Missing population support or unmatched funding")
    if not np.isclose(r["roc_tp"], y * TARGET, atol=1e-9, rtol=0):
        raise ValueError("Wrong matched recall")
    num = np.array([r["roc_fp"], r["ticks"] * 600, z - r["roc_bg_tp"], r["roc_bg_fp"],
                    (r["full_ticks"] - r["ticks"]) * 600, r["miss"], r["false_alarm"],
                    r["full_miss"] - r["miss"], r["full_false_alarm"] - r["false_alarm"],
                    r["queries"]], float)
    upper = den * [1, 3000, 1, 1, 3000, 1, 1, 1, 1, 1]
    if not np.all((num >= -1e-9) & (num <= upper + 1e-9)):
        raise ValueError("Impossible score")
    return np.stack((num, den))


def fields(array):
    return dict(zip(FIELDS, array.tolist(), strict=True))


def passes(values):
    lower = lambda key: values[key] < -1e-12
    protected = all(values[k] <= 1e-12 for k in BACKGROUND)
    fixed = all(values[k] <= 1e-12 for k in FIXED)
    joint = all(map(lower, STRICT)) and protected and fixed and abs(values["queries"]) <= 1e-12
    return dict(delay=lower("delay_seconds"), fpr=lower("fpr"), background=protected,
                fixed=fixed, joint=joint)


def bootstrap(count, draws):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return rng.multinomial(count, np.ones(count) / count, size=draws)


def paired(candidate, control, draws=DRAWS, *, gate=False):
    """Arrays have [day, (seed,tape), numerator/denominator, endpoint]."""
    if (candidate.shape != control.shape or not np.array_equal(candidate[:, :, 1], control[:, :, 1])
            or not np.array_equal(candidate[:, :, 0, -1], control[:, :, 0, -1])):
        raise ValueError("Mismatched supports or paid calls")
    num = candidate[:, :, 0] - control[:, :, 0]
    den = control[:, :, 1]
    delta = fields(num.sum((0, 1)) / den.sum((0, 1)))
    w = bootstrap(len(num), draws)
    distribution = (w @ num.sum(1)) / (w @ den.sum(1))
    if gate:
        # Pre-deployment only. Bonferroni over five training starts. This
        # small-sample percentile screen is not a guarantee of future safety.
        high = fields(np.quantile(distribution, 1 - .05 / len(t.SEEDS), axis=0))
        return dict(delta=delta, upper=high, accept=passes(delta)["joint"] and passes(high)["joint"])
    ci = np.quantile(distribution, [.025, .975], axis=0)
    group = [passes(fields(a)) for a in (num / den).reshape(-1, len(FIELDS))]
    daily = [passes(fields(a)) for a in num.sum(1) / den.sum(1)]
    trials = [passes(fields(a)) for a in num.sum(0) / den.sum(0)]
    pooled, upper = passes(delta), passes(fields(ci[1]))

    def counts(rows):
        return {key: sum(r[key] for r in rows) for key in pooled}

    stable = {("stable" if k == "joint" else "stable_" + k):
              pooled[k] and upper[k] and all(r[k] for r in daily + trials) for k in pooled}
    return dict(delta=delta, ci95=fields(ci.T), group_wins=counts(group),
                day_wins=counts(daily), trial_wins=counts(trials),
                joint_groups=counts(group)["joint"], **stable)


def summarize(rows, days, seeds, tapes, choices, draws=DRAWS):
    index = {(r["task"], r["profile"], r["day"], r["seed"], r["tape"], r["policy"]): r for r in rows}
    expected = set(product(t.TASKS, t.PROFILES, days, seeds, tapes, t.POLICIES))
    if len(rows) != len(index) or set(index) != expected:
        raise ValueError("Missing, duplicate or unexpected schedules")
    panels = []
    for task, p in product(t.TASKS, t.PROFILES):
        daily, arrays, summary = [], {}, {}
        for d in days:
            r = index[task, p, d, seeds[0], tapes[0], "supervised"]
            daily.append(dict(day=d, **{k: r[k] for k in ("n","positive","full_n","full_positive","quota")}))
        for policy in t.POLICIES:
            a = np.array([[fraction(index[task, p, d, s, h, policy])
                           for s, h in product(seeds, tapes)] for d in days])
            arrays[policy] = a
            summary[policy] = fields(a[:, :, 0].sum((0, 1)) / a[:, :, 1].sum((0, 1)))
        comparisons = [dict(candidate=a, control=b, **paired(arrays[a], arrays[b], draws))
                       for a, b in PAIRS]
        panels.append(dict(task=task, profile=p, groups=len(days)*len(seeds)*len(tapes),
                           accepted=sum(choices[task, p, s] for s in seeds), daily=daily,
                           summary=summary, comparisons=comparisons,
                           **{k: sum(r[k] for r in daily)
                              for k in ("n","positive","full_n","full_positive","quota")}))
    return dict(target=TARGET, draws=draws, panels=panels)
