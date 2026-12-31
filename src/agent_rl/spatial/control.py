"""Separate constrained policy searches with paired full-day perturbations."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from ..belief import flow as base, split
from ..concurrent.data import digest
from ..traffic.benchmark import write
from ..traffic.train import SEEDS
from ..utility import control as old, flow
from ..world.data import _read
from . import calibrate as c, metrics as m

ARMS = ("query", "wait", "rl")
# Costs use the order new miss, new FP, new delay, background miss, FP, delay.
# Both delays are normalized by the 50-minute post-warmup horizon.
WEIGHTS = {"slow": (2., 1., .55, 2., .85, .60), "sparse": (1., 2.4, .35, 1.5, 2., .35)}
# Absolute recall/FP limits plus non-regression on new misses & all background metrics.
INITIAL = np.array([4.,4.,1.,1.,2.,3.,2.,1.])
MASK = {"query": (1,0), "wait": (0,1), "rl": (1,1)}
EPOCHS = 4
SCALE = np.array([[.035],[.11]])
STEP = np.array([[.010],[.032]])


def outcomes(row):
    n,y = row["n"],row["positive"]
    b,z = row["full_n"]-n,row["full_positive"]-y
    if not (0 < y < n and 0 < z < b and row["queries"] == row["quota"]):
        raise ValueError("Invalid training population or service")
    return np.array([row["miss"]/y, row["false_alarm"]/(n-y), row["ticks"]/(5*n),
                     (row["full_miss"]-row["miss"])/z, (row["full_false_alarm"]-row["false_alarm"])/(b-z),
                     (row["full_ticks"]-row["ticks"])/(5*b)])


def gaps(x, ref):
    return np.r_[x[[0,3]]-(1-m.TARGET), x[[1,4]]-m.FPR_CAP, (x-ref)[[0,3,4,5]]]


def advance(task, actor, prices, direction, ref, paired):
    """The two trials share the pre-update multipliers and every failure draw."""
    if (paired.shape != (2,6) or ref.shape != (6,) or not np.isfinite(paired).all()
            or not np.isfinite(ref).all() or paired.min() < 0 or paired.max() > 1
            or ref.min() < 0 or ref.max() > 1):
        raise ValueError("Invalid full-day outcomes")
    diff = np.stack([gaps(x,ref) for x in paired])
    penalty = np.maximum(diff,0)
    cost = paired @ WEIGHTS[task] + penalty @ prices + 10*(penalty**2).sum(1)
    actor = actor - direction*STEP*np.tanh((cost[1]-cost[0])/.035)
    # Projected ascent on signed violations allows a price to fall again.
    prices = np.clip(prices + 20*diff.mean(0),0.,20.)
    return np.clip(actor,-4*SCALE,4*SCALE),prices


def trials(seed, arm):
    mask = np.array(MASK[arm])[:,None]
    for e in range(EPOCHS):
        rng = np.random.default_rng([seed, e, 12271])
        for i in rng.permutation(len(split.LEARN)):
            direction = mask * rng.choice([-1.,1.],size=(2,8))
            yield int(i), [seed,e,int(i),7211], direction


def reconstruct(task, arm, seed, record):
    actor, prices = flow.MYOPIC.copy(), INITIAL.copy()
    for (i,tape,direction),row in zip(trials(seed,arm),record["steps"],strict=True):
        if row["date"] != split.LEARN[i] or row["tape"] != tape:
            raise ValueError("Unexpected training trajectory")
        actor, prices = advance(task,actor,prices,direction,np.array(row["ref"]),np.array(row["trials"]))
    if not (np.array_equal(actor.round(10),record["actor"]) and
            np.array_equal(prices.round(8),record["prices"])):
        raise ValueError("Changed policy or dual variables")
    return np.array(record["actor"])


def inputs(folder):
    return dict(calibration=digest(folder/"calibration.json"), source=digest(__file__),
                flow=digest(flow.__file__), seeds=list(SEEDS), dates=list(split.LEARN),
                coverage={d:digest(c.ROOT/"context"/f"{d}.csv") for d in split.LEARN})


def restore(folder):
    stamp = inputs(folder)
    policies = {}
    for t,p in product(m.TASKS,m.PROFILES):
        obj = _read(folder/f"policy-{t}-{p}.json")
        if (obj["inputs"] != stamp or (obj["task"],obj["profile"]) != (t,p)
                or set(obj["policies"]) != {f"{a}-{s}" for a,s in product(ARMS,SEEDS)}):
            raise ValueError("Changed policy metadata")
        for a,s in product(ARMS,SEEDS):
            policies[t,p,a,s] = reconstruct(t,a,s,obj["policies"][f"{a}-{s}"])
    return policies


def train(folder, cells):
    stamp = inputs(folder)
    models,values = c.load(folder),old.values(c.read(folder))
    panels = [c.panel(d,models,ablate=False) for d in split.LEARN]
    for t,p in cells:
        table,law,value = models[0][0][1][t],models[0][0][2][t],values[t,p]
        policies = {}
        for seed in SEEDS:
            references = {}
            for arm in ARMS:
                steps = []
                actor, prices = flow.MYOPIC.copy(),INITIAL.copy()
                for i,tape,direction in trials(seed,arm):
                    group = panels[i]
                    if tuple(tape) not in references:
                        row,path = base.rollout(group.base,t,p,tape,table,law,base.SUPERVISED)
                        references[tuple(tape)] = outcomes(old.settle(group,t,table,value,row,path))
                    ref = references[tuple(tape)]
                    pair = []
                    for sign in (-1,1):
                        trial = actor + sign*SCALE*direction
                        row,path = flow.rollout(group,t,p,tape,table,law,value,trial)
                        pair.append(outcomes(old.settle(group,t,table,value,row,path)))
                    actor,prices = advance(t,actor,prices,direction,ref,np.stack(pair))
                    steps.append(dict(date=split.LEARN[i],tape=tape,ref=ref.tolist(),
                                      trials=[v.tolist() for v in pair]))
                rec = dict(steps=steps,actor=actor.round(10).tolist(),prices=prices.round(8).tolist())
                reconstruct(t,arm,seed,rec)
                policies[f"{arm}-{seed}"] = rec
            print("Learned",t,p,seed,flush=True)
        if inputs(folder) != stamp:
            raise ValueError("Changed learning inputs")
        write(folder/f"policy-{t}-{p}.json",dict(task=t,profile=p,inputs=stamp,policies=policies))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=c.ROOT)
    parser.add_argument("--task",choices=m.TASKS)
    parser.add_argument("--profile",choices=m.PROFILES)
    args = parser.parse_args()
    train(args.folder,product([args.task] if args.task else m.TASKS,
                              [args.profile] if args.profile else m.PROFILES))
