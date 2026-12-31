"""Descriptive audit of actual recall by routing cell in the rush stress test."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from docs.belief.verify import records
from src.agent_rl.belief import benchmark as b, fit, flow, model

ARMS = ("adaptive", "rl")


def counts(day, task, path, alarms):
    state = model.context(day, path.stop)
    positive = day.labels[task] & day.scored
    missed = positive & ~alarms
    return np.stack([np.bincount(state[mask], minlength=4)
                     for mask in (positive, missed)])


def evaluate(folder=b.ROOT):
    """Count supervised trajectories once per seed, just as in the paired CSV files."""
    shared, tables, laws, heads, actors = b.read_lock()
    reference = {(r["day"], r["task"], r["profile"], r["tape"], r["seed"], r["policy"]):
                 (r["positive"], r["miss"], r["immediate_pos"], r["immediate_miss"])
                 for r in records(folder) if r["mode"] == "rush" and r["policy"] in ARMS}
    result = {(t,p,a): np.zeros((2,4), dtype=int)
              for t,p,a in product(b.TASKS, b.PROFILES, ARMS)}
    for d in b.DAYS:
        panel = fit.panel(d, "rush", shared)
        for t,p,h in product(b.TASKS, b.PROFILES, b.TAPES):
            tape = [int(d.replace("-", "")), h]
            for arm in ARMS:
                cache = {}
                for seed in b.SEEDS:
                    actor = actors[t,p,seed][arm]
                    key = actor.tobytes()
                    if key not in cache:
                        _, path = flow.rollout(panel, t, p, tape, tables[t], laws[t], actor)
                        _, alert = model.classify(panel, t, path, heads[t,p], arm)
                        cache[key] = counts(panel.day, t, path, alert)
                    cell = cache[key]
                    total = (*cell.sum(1), *cell[:, ::2].sum(1))
                    if total != reference.pop((d,t,p,h,seed,arm)):
                        raise ValueError("Routing totals differ from published replay")
                    result[t,p,arm] += cell
    if reference:
        raise ValueError("Unaccounted replay")
    return dict(freeze=b.digest(b.ROOT/"lock.json"), mode="rush",
                panels=[dict(task=t, profile=p, policy=a, positives=v[0].tolist(),
                             misses=v[1].tolist()) for (t,p,a),v in result.items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=b.ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    b.write(args.output, evaluate(args.results))
