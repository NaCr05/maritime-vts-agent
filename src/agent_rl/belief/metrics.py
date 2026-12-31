"""Score actual alarms first. ROC interpolation is a separate, stricter check."""
from itertools import product

import numpy as np

from ..scheduling import metrics as prior
from ..scheduling.train import PROFILES, TASKS

MODES = ("day", "rush")
POLICIES = ("legacy", "erm", "dro", "adaptive", "info", "belief", "rl")
PAIRS = (("rl", "adaptive"), ("belief", "adaptive"), ("info", "adaptive"),
         ("rl", "belief"), ("rl", "info"), ("adaptive", "dro"), ("dro", "erm"),
         ("adaptive", "erm"), ("rl", "erm"), ("adaptive", "legacy"))
DRAWS, BOOTSTRAP_SEED, TARGET = prior.DRAWS, prior.BOOTSTRAP_SEED, prior.TARGET
FIELDS, fraction = prior.FIELDS, prior.fraction
SUPPORT = ("n", "positive", "full_n", "full_positive", "quota")
MISSES = {"new": "fixed_fnr", "background": "fixed_bg_fnr"}
EPS = 1e-12


def passes(delta, recall):
    """Candidate must meet both actual recall floors, including under resampling."""
    floor = min(recall.values()) >= TARGET - EPS
    fnr = delta["fixed_fnr"] <= EPS
    fpr = delta["fixed_fpr"] < -EPS
    delay = delta["delay_seconds"] < -EPS
    background = all(delta[k] <= EPS for k in ("fixed_bg_fnr", "fixed_bg_fpr", "bg_delay_seconds"))
    matched = delta["fpr"] < -EPS and max(delta["bg_fnr"], delta["bg_fpr"]) <= EPS
    actual = floor and fnr and fpr and delay and background and abs(delta["queries"]) <= EPS
    return dict(recall=floor, fnr=fnr, fpr=fpr, delay=delay, background=background,
                matched=matched, actual=actual, joint=actual and matched)


def _recall(arm, weights):
    result = {}
    for name, key in MISSES.items():
        miss, pos = arm[..., FIELDS.index(key)].transpose(2, 0, 1)
        days = 1 - miss.sum(1) / pos.sum(1)
        trials = 1 - miss.sum(0) / pos.sum(0)
        groups = 1 - miss / pos
        distribution = 1 - (weights @ miss.sum(1)) / (weights @ pos.sum(1))
        ci = np.quantile(distribution, [.025, .975]).tolist()
        pooled = float(1 - miss.sum() / pos.sum())
        minimum_day, minimum_trial = float(days.min()), float(trials.min())
        result[name] = dict(pooled=pooled, ci95=ci, minimum_day=minimum_day,
                            minimum_group=float(groups.min()), minimum_trial=minimum_trial,
                            days_ok=int((days >= TARGET-EPS).sum()),
                            groups_ok=int((groups >= TARGET-EPS).sum()),
                            trials_ok=int((trials >= TARGET-EPS).sum()),
                            stable=min(pooled, minimum_day, minimum_trial, ci[0]) >= TARGET-EPS)
    return result


def _wins(candidate, control, axis):
    # Reduce counts before forming ratios, even when the daily fleet sizes vary.
    if axis is not None:
        candidate, control = candidate.sum(axis), control.sum(axis)
    values = []
    for a, b in zip(candidate.reshape(-1, 2, len(FIELDS)),
                    control.reshape(-1, 2, len(FIELDS)), strict=True):
        delta = prior.fields((a[0] - b[0]) / a[1])
        scores = prior.fields(a[0] / a[1])
        values.append(passes(delta, {name: 1 - scores[k] for name, k in MISSES.items()}))
    return {k: sum(v[k] for v in values) for k in values[0]}


def stable(pair, recall, days, trials):
    pooled = passes(pair["delta"], {k: v["pooled"] for k, v in recall.items()})
    upper = passes({k: ci[1] for k, ci in pair["ci95"].items()},
                   {k: v["ci95"][0] for k, v in recall.items()})
    return {"stable_" + k: pooled[k] and upper[k] and pair["day_wins"][k] == days
            and pair["trial_wins"][k] == trials for k in pooled}


def paired(candidate, control, draws=DRAWS):
    """Arrays use [day, seed/tape, numerator/denominator, endpoint]."""
    if (candidate.ndim != 4 or candidate.shape[2:] != (2, len(FIELDS))
            or min(candidate.shape[:2]) <= 0 or draws < 1 or np.any(candidate[:, :, 1] <= 0)
            or not np.isfinite(candidate).all() or not np.isfinite(control).all()):
        raise ValueError("Invalid paired arrays")
    base = prior.paired(candidate, control, draws)
    pair = dict(delta=base["delta"], ci95=base["ci95"], group_wins=_wins(candidate, control, None),
                day_wins=_wins(candidate, control, 1), trial_wins=_wins(candidate, control, 0))
    days, trials = candidate.shape[:2]
    recall = _recall(candidate, prior.bootstrap(days, draws))
    pair.update(stable(pair, recall, days, trials))
    return dict(**pair, stable=pair["stable_joint"], actual_groups=pair["group_wins"]["actual"],
                joint_groups=pair["group_wins"]["joint"])


def summarize(rows, days, seeds, tapes, draws=DRAWS):
    """Require a complete grid. Different traffic modes never share denominators."""
    days, seeds, tapes = tuple(days), tuple(seeds), tuple(tapes)
    if draws < 1 or any(not a or len(set(a)) != len(a) for a in (days, seeds, tapes)):
        raise ValueError("Invalid study axes")
    keys = ("mode", "task", "profile", "day", "seed", "tape", "policy")
    index = {tuple(r[k] for k in keys): r for r in rows}
    expected = set(product(MODES, TASKS, PROFILES, days, seeds, tapes, POLICIES))
    if len(rows) != len(index) or set(index) != expected:
        raise ValueError("Missing, duplicate or unexpected runs")
    weights = prior.bootstrap(len(days), draws)
    population, panels = {}, []
    for mode, task, p in product(MODES, TASKS, PROFILES):
        daily, arms, scores, recall = [], {}, {}, {}
        for d in days:
            ref = index[mode, task, p, d, seeds[0], tapes[0], "adaptive"]
            support = {k: ref[k] for k in SUPPORT}
            if ref["quota"] != ref["full_n"] // PROFILES[p]:
                raise ValueError("Wrong service quota")
            for field, values in ((None, ("n", "full_n")), (task, ("positive", "full_positive"))):
                counts = tuple(ref[k] for k in values)
                if population.setdefault((mode, d, field), counts) != counts:
                    raise ValueError("Inconsistent population or targets")
            for s, h, a in product(seeds, tapes, POLICIES):
                row = index[mode, task, p, d, s, h, a]
                if any(row[k] != support[k] for k in SUPPORT):
                    raise ValueError("Mismatched support")
                # Replies and waiting can change across failure tapes. The supervised
                # path is shared across classifiers and seeds within a tape only.
                supervised = index[mode, task, p, d, seeds[0], h, "adaptive"]
                if a in ("legacy", "erm", "dro", "adaptive") and any(
                        row[k] != supervised[k] for k in ("ticks", "full_ticks")):
                    raise ValueError("Different supervised stopping times")
            daily.append(dict(day=d, **support))
        for a in POLICIES:
            arm = np.array([[fraction(index[mode, task, p, d, s, h, a])
                             for s, h in product(seeds, tapes)] for d in days])
            arms[a] = arm
            num, den = arm.sum((0, 1))
            scores[a] = prior.fields(num / den)
            recall[a] = _recall(arm, weights)
        comparisons = [dict(candidate=a, control=b, **paired(arms[a], arms[b], draws))
                       for a, b in PAIRS]
        panels.append(dict(mode=mode, task=task, profile=p, daily=daily, summary=scores,
                           groups=len(days)*len(seeds)*len(tapes), recall=recall,
                           comparisons=comparisons,
                           **{k: sum(r[k] for r in daily) for k in SUPPORT}))
    return dict(target=TARGET, draws=draws, panels=panels)
