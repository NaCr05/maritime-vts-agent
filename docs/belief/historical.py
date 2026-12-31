"""Repeat the old congestion failure as a diagnostic only, outside the new holdout."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from src.agent_rl.belief import benchmark as b, fit, flow, metrics as m, model
from src.agent_rl.nprank import benchmark as legacy, data as history


def margins(panel, day, models):
    """Inspect the original failure at fixed supervision, without replicating seeds."""
    _, tables, laws, heads, _ = models
    task, profile = "sparse", "tight"
    spec = heads[task, profile]
    rules = np.array([r["threshold"] for r in spec["adaptive"]])
    for tape in b.TAPES:
        key = [int(day.replace("-", "")), tape]
        _, path = flow.rollout(panel, task, profile, key, tables[task], laws[task],
                               flow.SUPERVISED)
        select = panel.day.scored
        cut = rules[model.context(panel.day, path.stop)]
        score, alerts = model.classify(panel, task, path, spec, "adaptive")
        assert np.array_equal(alerts, score >= cut)
        yield np.column_stack((panel.day.labels[task], path.stop == 0, score-cut))[select]


def diagnose(samples):
    positive, immediate, delta = np.concatenate(samples).T
    result = {}
    for name, mask in (("positive", positive == 1), ("negative", positive == 0)):
        early = mask & (immediate == 1)
        result[name] = dict(n=int(mask.sum()), alarms=int(np.sum(delta[mask] >= 0)),
                            immediate=int(early.sum()), immediate_alarms=int(np.sum(delta[early] >= 0)),
                            min_margin=float(delta[mask].min()), median_margin=float(np.median(delta[mask])))
    return result


def evaluate(auditor=None):
    models = b.read_lock()
    old = b.read(legacy.ROOT/"report.json")
    rows, samples = [], []
    for d in legacy.DAYS:
        panel = fit.encoder.encode(fit.prior.prepare(history.load(d)), models[0])
        samples.extend(margins(panel, d, models))
        rows.extend(b.evaluate(panel,d,"rush",models,b.SEEDS,b.TAPES,auditor))
        print("Historical only",d,len(rows),flush=True)
    # These windows and flags were used to diagnose the original failure.
    # Different support from the new split. The previous numbers stay separate.
    summary = []
    for t,p in product(m.TASKS,m.PROFILES):
        subset = [r for r in rows if r["task"] == t and r["profile"] == p]
        ref = next(item for item in old["panels"] if (item["task"],item["profile"]) == (t,p))
        result = {}
        for name in m.POLICIES:
            cell = [r for r in subset if r["policy"] == name]
            assert len(cell) == len(legacy.DAYS)*len(b.SEEDS)*len(b.TAPES)
            support = {(r["day"],r["full_n"],r["n"],r["positive"],r["quota"]) for r in cell}
            assert support == {(r["day"],r["full_n"],r["n"],r["positive"],r["quota"]) for r in ref["daily"]}
            num, den = sum(m.fraction(r) for r in cell)
            result[name] = m.prior.fields(num/den)
        summary.append(dict(task=t,profile=p,old=ref["summary"]["np"],
                            old_rl=ref["summary"]["joint"], current=result))
    return dict(previous_sha256=b.digest(legacy.ROOT/"report.json"),
                source_sha256=b.digest(legacy.ROOT/"cases/blind.json"),
                freeze=b.digest(b.ROOT/"lock.json"),dates=list(legacy.DAYS),
                runs=len(rows),panels=summary, sparse_tight_adaptive=diagnose(samples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    audit = b.Audit() if args.audit else None
    b.write(args.output,evaluate(audit))
    if audit:
        print("Audited",audit.count,"historical schedules")
