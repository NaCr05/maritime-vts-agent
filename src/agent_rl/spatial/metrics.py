"""Matched daily comparisons for a two-by-two query and wait intervention."""
from itertools import product
from math import fsum

import numpy as np

from ..belief import metrics as belief
from ..scheduling.metrics import bootstrap
from ..utility import metrics as prior

TASKS, PROFILES = prior.TASKS, prior.PROFILES
DRAWS, BOOTSTRAP_SEED = prior.DRAWS, prior.BOOTSTRAP_SEED
TARGET, FPR_CAP, EPS, SUPPORT = prior.TARGET, prior.FPR_CAP, prior.EPS, prior.SUPPORT
FIELDS = prior.FIELDS + ("alarm", "bg_alarm")
POLICIES = ("prior", "prior_rl", "temporal", "peer", "dual", "voi", "query", "wait", "rl")
SUPERVISED = ("prior", "temporal", "peer", "dual")
PAIRS = (("rl", "dual"), ("rl", "voi"), ("rl", "query"), ("rl", "wait"),
         ("query", "voi"), ("wait", "voi"), ("voi", "dual"), ("dual", "peer"),
         ("peer", "temporal"), ("dual", "prior"), ("rl", "prior_rl"))
KEYS = ("mode", "task", "profile", "day", "seed", "tape", "policy")
MATCHED = ("fpr", "bg_fnr", "bg_fpr")
REQUIRED = {
    "recall": ("fixed_fnr", "fixed_bg_fnr"),
    "fnr": ("fixed_fnr",),
    "fpr": ("fixed_fpr",),
    "delay": ("delay_seconds",),
    "background": ("fixed_bg_fnr", "fixed_bg_fpr", "bg_delay_seconds"),
    "matched": MATCHED,
    "actual": tuple(k for k in prior.FIELDS if k not in MATCHED),
    "joint": prior.FIELDS,
}


def fraction(row):
    """Retain numerator and denominator separately, including zero denominators."""
    n, y = row["n"], row["positive"]
    b, z = row["full_n"] - n, row["full_positive"] - y
    if not (0 <= y <= n and 0 <= z <= b and n+b > 0):
        raise ValueError("Impossible population counts")
    if row["queries"] != row["quota"]:
        raise ValueError("Unmatched paid queries")
    if y:
        if not np.isclose(row["roc_tp"], y*TARGET, rtol=0, atol=1e-9):
            raise ValueError("Wrong matched recall")
        matched = (row["roc_fp"], z-row["roc_bg_tp"], row["roc_bg_fp"])
        if any(not 0 <= row[k] <= 1 for k in ("roc_threshold", "roc_tie") if k in row):
            raise ValueError("Invalid matched cutoff")
    else:
        for k in ("roc_tp", "roc_fp", "roc_bg_tp", "roc_bg_fp"):
            if row[k] != -1:
                raise ValueError("Missing ROC sentinel")
        if any(v != -1 for k,v in row.items() if k.startswith("roc_")):
            raise ValueError("Unsupported ROC must use -1 for every ROC entry")
        matched = (0, 0, 0)
    miss, fp = row["miss"], row["false_alarm"]
    bg_miss = row["full_miss"] - miss
    bg_fp = row["full_false_alarm"] - fp
    num = np.array([matched[0], row["ticks"]*600, *matched[1:],
                    (row["full_ticks"]-row["ticks"])*600,
                    miss, fp, bg_miss, bg_fp, row["queries"],
                    y-miss+fp, z-bg_miss+bg_fp], dtype=float)
    den = np.array([n-y, n, z, b-z, b, y, n-y, z, b-z, n+b, n, b], dtype=float)
    upper = den * [1, 3000, 1, 1, 3000, 1, 1, 1, 1, 1, 1, 1]
    if not np.all((num >= -1e-9) & (num <= upper + 1e-9)):
        raise ValueError("Impossible outcome counts")
    return np.stack((num, den))


def validated(rows, days, seeds, tapes, draws):
    if draws < 1 or any(not a or len(set(a)) != len(a) for a in (days, seeds, tapes)):
        raise ValueError("Invalid study axes")
    index = {tuple(r[k] for k in KEYS): r for r in rows}
    expected = set(product(("day",), TASKS, PROFILES, days, seeds, tapes, POLICIES))
    if len(rows) != len(index) or set(index) != expected:
        raise ValueError("Missing, duplicate or unexpected runs")
    support, populations, data = {}, {}, {}
    for task, profile in product(TASKS, PROFILES):
        dates = []
        for d in days:
            ref = index["day", task, profile, d, seeds[0], tapes[0], "dual"]
            counts = {k: ref[k] for k in SUPPORT}
            if counts["quota"] != counts["full_n"] // PROFILES[profile]:
                raise ValueError("Wrong service quota")
            for label, cols in ((None, ("n", "full_n")), (task, ("positive", "full_positive"))):
                value = tuple(counts[k] for k in cols)
                if populations.setdefault((d, label), value) != value:
                    raise ValueError("Inconsistent population or targets")
            for s, h, a in product(seeds, tapes, POLICIES):
                row = index["day", task, profile, d, s, h, a]
                if any(row[k] != counts[k] for k in SUPPORT):
                    raise ValueError("Mismatched support")
                anchor = index["day", task, profile, d, seeds[0], h, "dual"]
                if a in SUPERVISED and any(row.get(k) != anchor.get(k) for k in (
                        "ticks", "full_ticks", "scored_queries", "failures", "denied",
                        "immediate", "full_immediate", "immediate_pos")):
                    raise ValueError("Different supervised scheduling paths")
            dates.append(dict(day=d, **counts))
        support[task, profile] = dates
        # Axes: policy, UTC day, seed, failure tape, numerator/denominator, metric.
        arms = np.array([fraction(index["day", task, profile, d, s, h, a])
                         for a,d,s,h in product(POLICIES, days, seeds, tapes)])
        arms = arms.reshape(len(POLICIES), len(days), len(seeds), len(tapes), 2, len(FIELDS))
        if not all(r["positive"] for r in dates):
            # Without one threshold per day, even a pooled matched ROC would be selective.
            arms[..., [FIELDS.index(k) for k in MATCHED]] = 0
        data[task, profile] = arms
    return support, data


def _rates(parts):
    num, den = parts[..., 0, :], parts[..., 1, :]
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)


def _fields(values):
    return {k: v if np.isfinite(v).all() else None
            for k,v in zip(FIELDS, values.tolist(), strict=True)}


def _summary(values):
    return {a: _fields(v) for a,v in zip(POLICIES, values, strict=True)}


def _bounds(samples):
    # Never drop an undefined draw to manufacture an interval.
    ok = np.isfinite(samples).all(0)
    ci = np.full((2, len(FIELDS)), np.nan)
    ci[:, ok] = np.quantile(samples[:, ok], [.025, .975], axis=0)
    return ci


def _contrast(values, replicas, *arms):
    """Two arms give a paired delta. Four give rl - query - wait + voi."""
    i = [POLICIES.index(a) for a in arms]
    def difference(x):
        v = x[i[0]] - x[i[1]]
        return v if len(i) == 2 else v - (x[i[2]] - x[i[3]])
    return dict(delta=_fields(difference(values)), ci95=_fields(_bounds(difference(replicas)).T))


def _limit(rates, i, metric, recall):
    """Apply the operating constraint to each daily, group and trial estimate."""
    def column(axis):
        x = rates[axis][i, ..., FIELDS.index(metric)]
        return 1-x if recall else x

    def passes(v):
        return v >= TARGET-EPS if recall else v <= FPR_CAP+EPS

    result = {}
    value = column("pooled")
    result["pooled"] = float(value) if np.isfinite(value) else None
    boot = column("draws")
    ci = np.quantile(boot, [.025, .975]).tolist() if np.isfinite(boot).all() else None
    result["ci95"] = ci
    stable = ci is not None and passes(value) and passes(ci[0 if recall else 1])
    complete = ci is not None
    for axis in ("day", "trial", "group"):
        x = column(axis)
        valid = np.isfinite(x)
        result[axis+"s_ok"] = int(passes(x).sum())
        result[axis+"s_valid"] = int(valid.sum())
        result[("minimum_" if recall else "maximum_")+axis] = (
            float(x.min() if recall else x.max()) if valid.all() else None)
        if axis != "group":
            complete = complete and valid.all()
            stable = stable and passes(x).all()
    result["stable"] = bool(stable) if complete else None
    return result


def _passes(delta, recall):
    # Guard each criterion separately when one population lacks class support.
    values = belief.passes({k: np.nan if v is None else v for k,v in delta.items()},
                           {k: np.nan if v is None else v for k,v in recall.items()})
    return {k: bool(v) if all(delta[field] is not None for field in REQUIRED[k]) else None
            for k,v in values.items()}


def _all(values):
    return None if None in values else all(values)


def _comparison(rates, a, b, recall, constraints):
    pair = _contrast(rates["pooled"], rates["draws"], a, b)
    pooled = _passes(pair["delta"], {k: v["pooled"] for k,v in recall.items()})
    upper = _passes({k: v and v[1] for k,v in pair["ci95"].items()},
                    {k: v["ci95"] and v["ci95"][0] for k,v in recall.items()})
    checks = {k: [pooled[k], upper[k]] for k in REQUIRED}
    for axis in ("day", "trial", "group"):
        left, right = (rates[axis][POLICIES.index(p)] for p in (a,b))
        results = [_passes(_fields(x-y), {g: 1-x[FIELDS.index(k)] for g,k in belief.MISSES.items()})
                   for x,y in zip(left, right, strict=True)]
        pair[axis+"_wins"] = {k: sum(r[k] is True for r in results) for k in REQUIRED}
        pair[axis+"_valid"] = {k: sum(r[k] is not None for r in results) for k in REQUIRED}
        if axis != "group":
            for k in REQUIRED:
                checks[k].extend(r[k] for r in results)
    pair.update({"stable_"+k: _all(v) for k,v in checks.items()})
    return dict(pair, candidate=a, control=b, stable=pair["stable_joint"],
                stable_constrained=_all([pair["stable_actual"], constraints["stable"]]),
                actual_groups=pair["group_wins"]["actual"], joint_groups=pair["group_wins"]["joint"])


def _panel(task, profile, dates, arms, weights):
    days = arms.sum((2, 3))
    replicas = np.stack([_rates(np.einsum("kd,dtm->ktm", weights, x)) for x in days])
    shape = (len(POLICIES), -1, 2, len(FIELDS))
    rates = dict(pooled=_rates(days.sum(1)), day=_rates(days), draws=replicas,
                 trial=_rates(arms.sum(1).reshape(shape)), group=_rates(arms.reshape(shape)))
    recall, fpr, constraints = {}, {}, {}
    for i,a in enumerate(POLICIES):
        recall[a] = {g: _limit(rates, i, k, True) for g,k in belief.MISSES.items()}
        fpr[a] = {g: _limit(rates, i, k, False)
                  for g,k in (("new", "fixed_fpr"), ("background", "fixed_bg_fpr"))}
        absolute = list(recall[a].values()) + list(fpr[a].values())
        limits = [v["pooled"] for v in absolute]
        pooled = None if None in limits else min(limits[:2]) >= TARGET-EPS and max(limits[2:]) <= FPR_CAP+EPS
        constraints[a] = dict(pooled=pooled, stable=_all([v["stable"] for v in absolute]))
    pairs = [_comparison(rates, a, b, recall[a], constraints[a]) for a,b in PAIRS]
    result = dict(mode="day", task=task, profile=profile, daily=dates,
                  groups=rates["group"].shape[1], summary=_summary(rates["pooled"]),
                  recall=recall, fpr=fpr, constraints=constraints, comparisons=pairs,
                  matched_available=all(r["positive"] > 0 for r in dates),
                  interaction=_contrast(rates["pooled"], replicas, "rl", "query", "wait", "voi"),
                  valid_draws=_fields(np.isfinite(replicas[0]).sum(0)),
                  **{k: sum(r[k] for r in dates) for k in SUPPORT})
    return result, replicas


def _counts(rows):
    """Activity totals over daily replays including every seed and failure tape."""
    result = {}
    for policy in POLICIES:
        runs = [r for r in rows if r["policy"] == policy]
        result[policy] = {}
        for k in ("n", "positive", "full_n", "full_positive", "immediate", "full_immediate",
                  "immediate_miss", "immediate_pos", "queries", "scored_queries", "failures",
                  "denied", "information", "ticks", "full_ticks"):
            vals = [r[k] for r in runs if k in r]
            if vals:
                if len(vals) != len(runs):
                    raise ValueError("Incomplete activity counts")
                total = fsum if k == "information" else sum
                result[policy][k] = total(vals)
    return result


def _breakdown(data, replicas, days, seeds, task=None):
    """Pool counts within each cell, then give each selected cell equal weight."""
    keys = [key for key in data if task is None or key[0] == task]

    def slice_rates(date=slice(None), seed=slice(None)):
        return np.mean([_rates(data[k][:, date][:, :, seed].sum((1, 2, 3))) for k in keys], axis=0)

    values = slice_rates()
    draws = np.mean([replicas[k] for k in keys], axis=0)
    contrasts = [dict(candidate=a, control=b, **_contrast(values, draws, a, b)) for a,b in PAIRS]
    by_month = {m: _summary(slice_rates(date=[i for i,d in enumerate(days) if d[:7] == m]))
                for m in sorted({d[:7] for d in days})}
    by_seed = {str(s): _summary(slice_rates(seed=[i])) for i,s in enumerate(seeds)}
    return dict(summary=_summary(values), contrasts=contrasts, month=by_month, seed=by_seed,
                valid_draws=_fields(np.isfinite(draws[0]).sum(0)),
                interaction=_contrast(values, draws, "rl", "query", "wait", "voi"))


def summarize(rows, days, seeds, tapes, draws=DRAWS):
    """Compare all interventions with common resampled UTC dates and paired fault tapes."""
    days, seeds, tapes = tuple(days), tuple(seeds), tuple(tapes)
    support, data = validated(rows, days, seeds, tapes, draws)
    weights = bootstrap(len(days), draws)
    panels, replicas = [], {}
    for task, profile in product(TASKS, PROFILES):
        key = task, profile
        panel, replicas[key] = _panel(task, profile, support[key], data[key], weights)
        panels.append(panel)
    macro = _breakdown(data, replicas, days, seeds)
    macro["counts"] = _counts(rows)
    macro["by_task"] = {t: _breakdown(data, replicas, days, seeds, t) for t in TASKS}
    return dict(target=TARGET, fpr_cap=FPR_CAP, draws=draws, panels=panels, breakdown=macro)
