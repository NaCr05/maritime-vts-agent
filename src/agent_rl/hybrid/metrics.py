"""Macro over seeds within a question, then micro over questions.

Slices are computed after rollout. A vessel component is sampled as a unit,
including repeated goals and both members of each comparison.
"""
from collections import defaultdict
import csv

import numpy as np

from .routing import ANCHOR, FQ, Q, SL

METRICS = ("coverage", "return", "credits", "calls", "rl_used", "supervised_used",
           "failures", "recoveries", "calls_6plus")


def score(trace):
    steps = trace["steps"]
    return (trace["decision"] != "abstain", trace["reward"], trace["credits"], len(steps),
            any(s["expert"] in (FQ, Q) for s in steps), any(s["expert"] == SL for s in steps),
            sum(s.get("failed", False) for s in steps), sum(s.get("tool") == "backup" for s in steps),
            len(steps) >= 6)


def slices(row):
    d = row["diagnostics"]
    yield "all"
    if row["goal"] not in ("joint", "staged"):
        yield row["kind"]
    if not d["feasible"]:
        yield "infeasible"
        return
    yield "feasible"
    if row["goal"] == "short":
        if d["one"]:
            yield "one_call"
        yield "single" if d["single"] else "switch"
    elif d["min_calls"] >= 6:
        yield "six_required"


def bootstrap(groups, differences, draws=10000):
    labels, ix = np.unique(groups, return_inverse=True)
    weights = np.random.default_rng(20261227).multinomial(
        len(labels), np.full(len(labels), 1 / len(labels)), size=draws)
    sums = np.zeros((len(labels), differences.shape[1]))
    np.add.at(sums, ix, differences)
    n = (weights @ np.bincount(ix))[:, None]
    return np.quantile((weights @ sums) / n, [0.025, 0.975], axis=0)


def summarize(rows, draws=10000):
    buckets = defaultdict(list)
    for row in rows:
        scores = {name: np.mean([score(t) for t in traces], axis=0)
                  for name, traces in row["traces"].items()}
        for tag in slices(row):
            key = row["split"], row["goal"], row["budget"], tag
            buckets[key].append((row["group"], scores, row))
    summary, paired = [], []
    for (split, goal, budget, tag), data in sorted(buckets.items()):
        groups = [x[0] for x in data]
        common = dict(split=split, goal=goal, budget=budget, subset=tag, cases=len(data),
                      groups=len(set(groups)), feasible=sum(x[2]["diagnostics"]["feasible"] for x in data))
        values = {name: np.array([x[1][name] for x in data]) for name in data[0][1]}
        for name, scores in values.items():
            counts = []
            if name in (Q, "hybrid"):
                counts = [sum(t["decision"] != "abstain" for t in samples)
                          for samples in zip(*(x[2]["traces"][name] for x in data), strict=True)]
            stats = {k: round(float(v), 6) for k, v in zip(METRICS, scores.mean(axis=0))}
            summary.append(dict(**common, policy=name, certified=round(float(scores[:, 0].sum()), 6),
                                **stats, seed_counts=" ".join(map(str, counts))))
        refs = [ANCHOR, SL, FQ, Q, "no_rl"]
        if goal != "short":
            refs.append("cheap_first")
        differences = np.column_stack([(values["hybrid"] - values[ref])[:, :2] for ref in refs])
        lo, hi = bootstrap(groups, differences, draws)
        for i, ref in enumerate(refs):
            d = differences[:, 2 * i]
            stats = {}
            for j, key in enumerate(("coverage", "return"), 2 * i):
                stats["delta_" + key] = round(float(differences[:, j].mean()), 6)
                stats[key + "_lo"] = round(float(lo[j]), 6)
                stats[key + "_hi"] = round(float(hi[j]), 6)
            paired.append(dict(**common, policy="hybrid", baseline=ref,
                               wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                               ties=int((d == 0).sum()), **stats))
    return summary, paired


def write_csv(stream, records):
    writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
