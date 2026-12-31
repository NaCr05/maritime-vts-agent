"""Fit task-specific actors inside a hard watch envelope using full-day cost differences."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from ..belief import flow as base
from ..concurrent.data import digest
from ..spatial import control as search, metrics as m
from ..traffic.benchmark import write
from ..traffic.train import SEEDS
from ..utility import control as utility
from ..utility.flow import MYOPIC
from ..world.data import _read
from . import flow
from .flow import rollout
from .ledger import audit

ARMS = search.ARMS
__all__ = ["ARMS", "MYOPIC", "audit", "restore", "rollout", "train"]


def trials(seed, arm, dates):
    """Pair directions and failures across all three independent optimizations."""
    mask = np.asarray(search.MASK[arm])[:, None]
    for epoch in range(search.EPOCHS):
        rng = np.random.default_rng([seed, epoch, 12271])
        for i in rng.permutation(len(dates)):
            signs = mask * rng.choice([-1., 1.], size=MYOPIC.shape)
            yield dates[i], [seed, epoch, int(i), 7211], signs


def reconstruct(task, arm, seed, dates, record):
    actor, prices = MYOPIC.copy(), search.INITIAL.copy()
    for (date, tape, signs), entry in zip(trials(seed, arm, dates), record["steps"], strict=True):
        if entry["date"] != date or entry["tape"] != tape:
            raise ValueError("Unexpected training trajectory")
        actor, prices = search.advance(task, actor, prices, signs, np.array(entry["ref"]),
                                       np.array(entry["trials"]))
    if not (np.array_equal(actor.round(10), record["actor"]) and
            np.array_equal(prices.round(8), record["prices"])):
        raise ValueError("Changed policy or dual variables")
    return np.array(record["actor"])


def inputs(folder):
    from . import data
    return dict(calibration=digest(folder/"calibration.json"), source=digest(__file__),
                flow=digest(flow.__file__), search=digest(search.__file__),
                seeds=list(SEEDS), dates=list(data.LEARN), learning=data.signature(data.LEARN))


def restore(folder):
    stamp = inputs(folder)
    policies = {}
    for t, p in product(m.TASKS, m.PROFILES):
        obj = _read(folder/f"policy-{t}-{p}.json")
        if (obj["inputs"] != stamp or (obj["task"], obj["profile"]) != (t, p)
                or set(obj["policies"]) != {f"{a}-{s}" for a, s in product(ARMS, SEEDS)}):
            raise ValueError("Changed policy metadata")
        for a, s in product(ARMS, SEEDS):
            policies[t, p, a, s] = reconstruct(t, a, s, stamp["dates"], obj["policies"][f"{a}-{s}"])
    return policies


def _fit(task, profile, seed, panels, table, law, value):
    references, policies = {}, {}

    def measure(group, trajectory):
        return search.outcomes(utility.settle(group, task, table, value, *trajectory))

    dates = tuple(panels)
    for arm in ARMS:
        actor, prices = MYOPIC.copy(), search.INITIAL.copy()
        steps = []
        for date, tape, signs in trials(seed, arm, dates):
            group = panels[date]
            if tuple(tape) not in references:
                reference = base.rollout(group.base, task, profile, tape, table, law, base.SUPERVISED)
                references[tuple(tape)] = measure(group, reference)
            ref = references[tuple(tape)]
            pair = []
            for scale in (-1, 1):
                trial = actor + scale * search.SCALE * signs
                path = rollout(group, task, profile, tape, table, law, value, trial)
                pair.append(measure(group, path))
            actor, prices = search.advance(task, actor, prices, signs, ref, np.stack(pair))
            steps.append(dict(date=date, tape=tape, ref=ref.tolist(), trials=[v.tolist() for v in pair]))
        record = dict(steps=steps, actor=actor.round(10).tolist(), prices=prices.round(8).tolist())
        reconstruct(task, arm, seed, dates, record)
        policies[f"{arm}-{seed}"] = record
    return policies


def train(folder, cells):
    from . import calibrate as c
    stamp = inputs(folder)
    models, rules = c.load(folder), c.read(folder)
    values = utility.values(rules)
    _, tables, laws, *_ = models[0][0]
    panels = {d: c.panel(d, models, rules) for d in stamp["dates"]}
    for task, profile in cells:
        policies = {}
        for seed in SEEDS:
            policies.update(_fit(task, profile, seed, panels, tables[task], laws[task], values[task, profile]))
            print("Learned", task, profile, seed, flush=True)
        if inputs(folder) != stamp:
            raise ValueError("Changed learning inputs")
        write(folder/f"policy-{task}-{profile}.json",
              dict(task=task, profile=profile, inputs=stamp, policies=policies))


if __name__ == "__main__":
    from .data import ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--task", choices=m.TASKS)
    parser.add_argument("--profile", choices=m.PROFILES)
    args = parser.parse_args()
    train(args.folder, product([args.task] if args.task else m.TASKS,
                               [args.profile] if args.profile else m.PROFILES))
