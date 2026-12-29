"""Secondary threshold-only sensitivity on the supervised scheduling path.

All cutoffs are computed on CAL before opening held-out panels. These choices
never feed into training, validation or action selection.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from docs.nprank.calibration import examples
from docs.nprank.verify import records
from src.agent_rl.nprank import benchmark as b, rank


def empirical(scores, y, mask):
    """Highest inclusive threshold allowing at most floor(n/10) misses per group."""
    if rank.ALPHA != .10:
        raise ValueError("This comparison is specific to a 10% miss target")
    pos = [np.sort(scores[y & m]) for m in (mask, ~mask)]
    if not all(map(len, pos)):
        raise ValueError("Missing positives")
    return float(min(x[len(x)//10] for x in pos))


def thresholds(models):
    shared, tables, params, _, heads = models
    days = [rank.panel(day, shared) for day in rank.CAL]
    limits = {}
    for task, p in product(b.TASKS, b.PROFILES):
        ref = params[task, p, b.SEEDS[0]]["np"]
        x, y, mask = examples(days, task, p, tables[task], ref)
        for arm in rank.ARMS:
            spec = heads[task, p][arm]
            score = rank.predict(x, spec["model"])
            cut = empirical(score, y, mask)
            threshold = spec["rule"]["threshold"]
            if threshold > cut or threshold != rank.calibrate(score, y, mask)["threshold"]:
                raise ValueError("Inconsistent calibration")
            limits[task, p, arm] = dict(empirical=cut, np=threshold)
    return limits


def counts(score, y, mask, cutoff):
    missed = y & (score < cutoff)
    false = ~y & (score >= cutoff)
    return dict(miss=int(missed[mask].sum()), false_alarm=int(false[mask].sum()),
                full_miss=int(missed.sum()), full_false_alarm=int(false.sum()))


def rates(rows):
    def total(key):
        return sum(r[key] for r in rows)

    positives = total("positive")
    negatives = total("n") - positives
    bg_pos = total("full_positive") - positives
    bg_neg = total("full_n") - total("full_positive") - negatives
    return dict(recall=1-total("miss")/positives, fpr=total("false_alarm")/negatives,
                bg_recall=1-(total("full_miss")-total("miss"))/bg_pos,
                bg_fpr=(total("full_false_alarm")-total("false_alarm"))/bg_neg)


def evaluate(folder=b.ROOT):
    models, _ = b.read_lock()
    shared, tables, params, cuts, heads = models
    limits = thresholds(models)
    # The supervised schedule is independent of the RL initialization.
    saved = {(r["day"], r["task"], r["profile"], r["tape"], r["policy"]): r
             for r in records(folder) if r["seed"] == b.SEEDS[0] and r["policy"] in rank.ARMS}
    rows = []
    for day in b.DAYS:
        panel = b.prepare(day, shared)
        for task, p, tape in product(b.TASKS, b.PROFILES, b.TAPES):
            ref = params[task, p, b.SEEDS[0]]["np"]
            key = [int(day.replace("-", "")), tape]
            _, path = b.env.rollout(panel, task, p, key, tables[task], ref, cuts[task, p], trace=True)
            x = rank.features(panel, path)
            y, mask = panel.day.labels[task], panel.day.scored
            for arm in rank.ARMS:
                old = saved.pop((day, task, p, tape, arm))
                score = rank.predict(x, heads[task, p][arm]["model"])
                support = {k: old[k] for k in ("positive", "full_positive", "n", "full_n")}
                for name, cutoff in limits[task, p, arm].items():
                    c = counts(score, y, mask, cutoff)
                    if name == "np" and any(old[k] != v for k, v in c.items()):
                        raise ValueError("Published threshold counts do not match")
                    rows.append(dict(day=day, task=task, profile=p, tape=tape, arm=arm,
                                     method=name, threshold=cutoff, **support, **c))
    if saved:
        raise ValueError("Extra test rows")
    summary = []
    for t, p, a, method in product(b.TASKS, b.PROFILES, rank.ARMS, ("empirical", "np")):
        cell = [r for r in rows if (r["task"], r["profile"], r["arm"], r["method"]) == (t, p, a, method)]
        summary.append(dict(task=t, profile=p, arm=a, method=method, **rates(cell)))
    return dict(summary=summary, runs=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=b.ROOT)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    b.write(args.output, evaluate(args.results))
