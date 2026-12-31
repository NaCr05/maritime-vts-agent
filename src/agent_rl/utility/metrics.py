"""Paired scheduling outcomes and absolute operating constraints for each population."""
from itertools import product

import numpy as np

from ..belief import metrics as previous
from ..scheduling import metrics as prior

MODES, TASKS, PROFILES = previous.MODES, previous.TASKS, previous.PROFILES
DRAWS, BOOTSTRAP_SEED, TARGET = prior.DRAWS, prior.BOOTSTRAP_SEED, prior.TARGET
FIELDS, fraction, paired = prior.FIELDS, prior.fraction, previous.paired
EPS, SUPPORT = previous.EPS, previous.SUPPORT
FPR_CAP = .80
POLICIES = ("erm", "adaptive", "prior_rl", "gru", "plain", "dual", "voi", "rl")
SUPERVISED = ("erm", "adaptive", "gru", "plain", "dual")
PAIRS = (("rl", "dual"), ("rl", "voi"), ("voi", "dual"), ("dual", "plain"),
         ("plain", "gru"), ("dual", "adaptive"), ("rl", "adaptive"),
         ("rl", "prior_rl"), ("rl", "erm"), ("dual", "erm"))


def _false_positives(arm, weights):
    """Recompute rates from counts. Day clusters keep all seeds and failure tapes together."""
    result = {}
    for name, key in (("new", "fixed_fpr"), ("background", "fixed_bg_fpr")):
        fp, neg = arm[..., FIELDS.index(key)].transpose(2, 0, 1)
        days = fp.sum(1) / neg.sum(1)
        trials = fp.sum(0) / neg.sum(0)
        groups = fp / neg
        distribution = (weights @ fp.sum(1)) / (weights @ neg.sum(1))
        ci = np.quantile(distribution, [.025, .975]).tolist()
        pooled = float(fp.sum() / neg.sum())
        worst_day, worst_trial = float(days.max()), float(trials.max())
        result[name] = dict(pooled=pooled, ci95=ci, maximum_day=worst_day,
                            maximum_group=float(groups.max()), maximum_trial=worst_trial,
                            days_ok=int((days <= FPR_CAP + EPS).sum()),
                            groups_ok=int((groups <= FPR_CAP + EPS).sum()),
                            trials_ok=int((trials <= FPR_CAP + EPS).sum()),
                            stable=max(pooled, worst_day, worst_trial, ci[1]) <= FPR_CAP + EPS)
    return result


def validated(rows, days, seeds, tapes, draws, modes=MODES):
    """Validate all arms before comparing them or constructing descriptive slices."""
    if draws < 1 or any(not a or len(set(a)) != len(a) for a in (days, seeds, tapes)):
        raise ValueError("Invalid study axes")
    keys = ("mode", "task", "profile", "day", "seed", "tape", "policy")
    index = {tuple(r[k] for k in keys): r for r in rows}
    expected = set(product(modes, TASKS, PROFILES, days, seeds, tapes, POLICIES))
    if len(rows) != len(index) or set(index) != expected:
        raise ValueError("Missing, duplicate or unexpected runs")
    support = {}
    populations = {}
    for z, t, p, d in product(modes, TASKS, PROFILES, days):
        ref = index[z, t, p, d, seeds[0], tapes[0], "dual"]
        counts = {k: ref[k] for k in SUPPORT}
        support[z, t, p, d] = dict(day=d, **counts)
        first = ref.get("first_n", 0)
        if "+" in d and (z != "rush" or not 0 < first < ref["full_n"]):
            raise ValueError("Invalid daily partition")
        if "+" not in d and first:
            raise ValueError("Unexpected daily partition")
        if ref["quota"] != first // PROFILES[p] + (ref["full_n"]-first) // PROFILES[p]:
            raise ValueError("Wrong service quota")
        n, y = ref["n"], ref["positive"]
        if not (0 < y < n and 0 < ref["full_positive"] - y < ref["full_n"] - n):
            raise ValueError(f"Missing class support for {z} {d} {t} {p}")
        for key, pair in (((z, d), (n, ref["full_n"])), ((z, d, t), (y, ref["full_positive"]))):
            if populations.setdefault(key, pair) != pair:
                raise ValueError("Inconsistent population or targets")
        for s, h, a in product(seeds, tapes, POLICIES):
            row = index[z, t, p, d, s, h, a]
            if row.get("first_n",0) != first:
                raise ValueError("Different daily populations")
            if row["queries"] != counts["quota"] or any(row[k] != counts[k] for k in SUPPORT):
                raise ValueError("Mismatched support or paid queries")
            # Faults can alter waiting. Compare supervised paths on the same tape only.
            anchor = index[z, t, p, d, seeds[0], h, "dual"]
            if a in SUPERVISED and any(row.get(k) != anchor.get(k) for k in (
                    "ticks", "full_ticks", "scored_queries", "failures", "denied",
                    "immediate", "full_immediate")):
                raise ValueError("Different supervised paths on the same tape")
    arrays = {}
    for z, t, p, a in product(modes, TASKS, PROFILES, POLICIES):
        arm = np.array([[fraction(index[z, t, p, d, s, h, a])
                         for s, h in product(seeds, tapes)] for d in days])
        if not np.isfinite(arm).all():
            raise ValueError("Non-finite rate input")
        arrays[z, t, p, a] = arm
    return support, arrays


def summarize(rows, days, seeds, tapes, draws=DRAWS, *, modes=MODES):
    """Report the original relative tests and a separate two-population safety check."""
    days, seeds, tapes = tuple(days), tuple(seeds), tuple(tapes)
    support, arrays = validated(rows, days, seeds, tapes, draws, modes)
    weights = prior.bootstrap(len(days), draws)
    panels = []
    for z, t, p in product(modes, TASKS, PROFILES):
        daily = [support[z, t, p, d] for d in days]
        scores, recall, fpr, constraints = {}, {}, {}, {}
        for a in POLICIES:
            arm = arrays[z, t, p, a]
            num, den = arm.sum((0, 1))
            scores[a] = prior.fields(num / den)
            recall[a] = previous._recall(arm, weights)
            fpr[a] = _false_positives(arm, weights)
            constraints[a] = dict(
                pooled=all(recall[a][k]["pooled"] >= TARGET - EPS and
                           fpr[a][k]["pooled"] <= FPR_CAP + EPS for k in recall[a]),
                stable=all(recall[a][k]["stable"] and fpr[a][k]["stable"] for k in recall[a]))
        comparisons = []
        for a, b in PAIRS:
            result = paired(arrays[z, t, p, a], arrays[z, t, p, b], draws)
            comparisons.append(dict(candidate=a, control=b, **result,
                                    stable_constrained=result["stable_actual"] and constraints[a]["stable"]))
        panels.append(dict(mode=z, task=t, profile=p, daily=daily, summary=scores,
                           groups=len(days)*len(seeds)*len(tapes), recall=recall, fpr=fpr,
                           constraints=constraints, comparisons=comparisons,
                           **{k: sum(r[k] for r in daily) for k in SUPPORT}))
    return dict(target=TARGET, fpr_cap=FPR_CAP, draws=draws, panels=panels)
