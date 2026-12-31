"""Constrained policy search over interruptible options with full-day returns."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from ..belief import flow as base
from ..concurrent.data import digest
from ..coverage import benchmark as previous, calibrate, data
from ..spatial import control as search, metrics as m
from ..traffic.benchmark import write
from ..traffic.train import SEEDS
from ..world.data import _read
from . import flow, risk

# Query, release vs watch, duration. The fixed actor retrains with no multi-tick options.
MASK = {"fixed": (1,1,0), "query": (1,0,0), "wait": (0,1,1), "rl": (1,1,1)}
ARMS = tuple(MASK)
SCALE = np.array([[.035],[.15],[.25]])
STEP = np.array([[.010],[.04],[.07]])
DIRECTIONS = 3


def trials(seed, arm, dates):
    mask = np.asarray(MASK[arm])[:, None]
    for epoch in range(search.EPOCHS):
        rng = np.random.default_rng([seed, epoch, 62311])
        for i in rng.permutation(len(dates)):
            signs = mask * rng.choice([-1., 1.], size=(DIRECTIONS, *flow.MYOPIC.shape))
            yield dates[i], [seed, epoch, int(i), 7211], signs


def advance(task, actor, prices, signs, ref, pairs):
    """Antithetic gradient in units of each head's perturbation scale.

    At gamma=1, charge one tick for every occupied slot including time asleep.
    Aggregate once per day, never once per decision. Shared congestion and
    delayed changes in the controller are part of the sampled return.
    """
    if (pairs.shape != (DIRECTIONS,2,6) or ref.shape != (6,)
            or not np.isfinite(pairs).all() or not np.isfinite(ref).all()
            or pairs.min() < 0 or pairs.max() > 1 or ref.min() < 0 or ref.max() > 1):
        raise ValueError("Invalid daily return")
    diff = np.stack([search.gaps(x,ref) for x in pairs.reshape(-1,6)]).reshape(DIRECTIONS,2,-1)
    excess = np.maximum(diff, 0.)
    loss = pairs @ search.WEIGHTS[task] + excess @ prices + 10*(excess**2).sum(2)
    weight = np.tanh((loss[:,1]-loss[:,0])/.035)
    gradient = (weight[:,None,None]*signs).mean(0)
    actor = np.clip(actor-STEP*gradient, -4*SCALE, 4*SCALE)
    prices = np.clip(prices+20*diff.mean((0,1)), 0., 20.)
    return actor, prices


def reconstruct(task, arm, seed, dates, record):
    actor, prices = flow.MYOPIC.copy(), search.INITIAL.copy()
    for (date,tape,signs), entry in zip(trials(seed,arm,dates), record["steps"], strict=True):
        if entry["date"] != date or entry["tape"] != tape:
            raise ValueError("Unexpected training trajectory")
        actor, prices = advance(task,actor,prices,signs,np.array(entry["ref"]),np.array(entry["trials"]))
    if not (np.array_equal(actor.round(10),record["actor"]) and
            np.array_equal(prices.round(8),record["prices"])):
        raise ValueError("Changed policy or dual variables")
    return np.array(record["actor"])


def inputs(folder):
    return dict(calibration=digest(folder/"risk.json"), source=digest(__file__),
                flow=digest(flow.__file__), search=digest(search.__file__),
                seeds=list(SEEDS), dates=list(data.LEARN), learning=data.signature(data.LEARN))


def restore(folder):
    stamp = inputs(folder)
    policies = {}
    for t,p in product(m.TASKS,m.PROFILES):
        obj = _read(folder/f"policy-{t}-{p}.json")
        records = obj["policies"]
        if (obj["inputs"] != stamp or (obj["task"],obj["profile"]) != (t,p)
                or set(records) != {f"{a}-{s}" for a,s in product(ARMS,SEEDS)}):
            raise ValueError("Changed policy metadata")
        for a,s in product(ARMS,SEEDS):
            policies[t,p,a,s] = reconstruct(t,a,s,stamp["dates"],records[f"{a}-{s}"])
    return policies


def _fit(task, profile, seed, panels, table, law, value, init):
    references, policies = {}, {}
    dates = tuple(panels)

    def measure(group, tape, actor, single):
        row, path = flow.rollout(group,task,profile,tape,table,law,value,init,actor,single=single)
        settled = base.evaluate(group.base.day,task,row,path,path.score,path.alert)
        return search.outcomes(settled)

    for arm in ARMS:
        single = arm == "fixed"
        actor, prices = flow.MYOPIC.copy(), search.INITIAL.copy()
        steps = []
        for date,tape,signs in trials(seed,arm,dates):
            group = panels[date]
            key = single,tuple(tape)
            if key not in references:
                references[key] = measure(group,tape,flow.MYOPIC,single)
            ref = references[key]
            pairs = np.array([[measure(group,tape,actor+k*SCALE*sign,single) for k in (-1,1)]
                              for sign in signs])
            actor, prices = advance(task,actor,prices,signs,ref,pairs)
            steps.append(dict(date=date,tape=tape,ref=ref.tolist(),trials=pairs.tolist()))
        record = dict(steps=steps,actor=actor.round(10).tolist(),prices=prices.round(8).tolist())
        reconstruct(task,arm,seed,dates,record)
        policies[f"{arm}-{seed}"] = record
    return policies


def train(folder, cells):
    stamp = inputs(folder)
    models, rules, *_ = previous.check_lock()
    init, values = risk.read(folder), risk.values()
    _, tables, laws, *_ = models[0][0]
    panels = {d:calibrate.panel(d,models,rules) for d in stamp["dates"]}
    for task,profile in cells:
        policies = {}
        for seed in SEEDS:
            policies.update(_fit(task,profile,seed,panels,tables[task],laws[task],
                                 values[task],init[task,profile]))
            print("Learned",task,profile,seed,flush=True)
        if inputs(folder) != stamp:
            raise ValueError("Changed learning inputs")
        write(folder/f"policy-{task}-{profile}.json",
              dict(task=task,profile=profile,inputs=stamp,policies=policies))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=risk.ROOT)
    parser.add_argument("--task",choices=m.TASKS)
    parser.add_argument("--profile",choices=m.PROFILES)
    args = parser.parse_args()
    train(args.folder,product([args.task] if args.task else m.TASKS,
                              [args.profile] if args.profile else m.PROFILES))
