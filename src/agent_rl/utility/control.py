"""Train residual scheduling policies against differences in realized episode costs."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from ..belief import flow as base, split
from ..concurrent.data import digest
from ..traffic.benchmark import write
from ..traffic.train import SEEDS, TAPES
from ..world.data import _read
from . import calibrate as c, flow, metrics as m

EPOCHS = 3
SCALE = np.array([[.045], [.18]])
STEP = np.array([[.012], [.048]])


def values(rules):
    law = _read(c.prior.ROOT/"weights"/"shared.json")["laws"]
    return {(t,p): flow.Value(law[t], rules[t+"-"+p]["dual"]["threshold"])
            for t,p in product(m.TASKS,m.PROFILES)}


def settle(group,t,table,value,row,path):
    score = c.decision(group,t,path,table,"dual")
    return base.evaluate(group.base.day,t,row,path,score,score >= value.cut)


def cost(row, ref):
    """Full-day loss with absolute constraints and a penalty for background regressions."""
    a = m.fraction(row)
    b = m.fraction(ref)
    if not np.array_equal(a[1],b[1]) or row["queries"] != ref["queries"]:
        raise ValueError("Incomparable episodes")
    v, baseline = (m.prior.fields(x[0]/x[1]) for x in (a,b))
    total = 0.
    for prefix in ("", "bg_"):
        miss, fp, delay = ("fixed_"+prefix+"fnr","fixed_"+prefix+"fpr",prefix+"delay_seconds")
        total += (v[fp] + 2*v[miss] + .30*v[delay]/3000
                  + 6*max(0.,v[miss]-(1-m.TARGET)) + 2*max(0.,v[fp]-m.FPR_CAP))
        if prefix:
            total += 2*sum(max(0.,v[k]-baseline[k]) for k in (miss,fp))
            total += .30*max(0.,v[delay]-baseline[delay])/3000
    return float(total)


def trials(seed):
    for epoch in range(EPOCHS):
        rng = np.random.default_rng([seed,epoch,30610])
        for i in rng.permutation(len(split.LEARN)):
            direction = rng.choice([-1.,1.],size=flow.MYOPIC.shape)
            yield int(i), [seed,epoch,int(i),7013], direction


def update(actor, direction, losses):
    loss = np.asarray(losses,float)
    if loss.shape != (2,2) or not np.isfinite(loss).all():
        raise ValueError("Need two signs and two modes")
    value = .5*(loss.max(1)+loss.mean(1))
    # Antithetic policy search in normalized coordinates. Each sign has identical faults.
    difference = (value[1]-value[0])/2
    return np.clip(actor-STEP*direction*np.tanh(difference/.008),-4*SCALE,4*SCALE)


def reconstruct(seed, record):
    actor = flow.MYOPIC.copy()
    for (i,tape,direction),step in zip(trials(seed),record["steps"],strict=True):
        if step["date"] != split.LEARN[i] or step["tape"] != tape:
            raise ValueError("Wrong trajectory index")
        actor = update(actor,direction,step["losses"])
    if not np.array_equal(actor.round(10),record["actor"]):
        raise ValueError("Non-reproducible policy update")
    return np.asarray(record["actor"])


def inputs(folder):
    return dict(calibration=digest(folder/"calibration.json"), control=digest(__file__),
                flow=digest(flow.__file__),dates=list(split.LEARN),seeds=list(SEEDS))


def restore(folder):
    actors = {}
    for t,p in product(m.TASKS,m.PROFILES):
        record = _read(folder/f"policy-{t}-{p}.json")
        if (record["inputs"] != inputs(folder) or (record["task"],record["profile"]) != (t,p)
                or set(record["policies"]) != set(map(str,SEEDS))):
            raise ValueError("Changed policy metadata")
        for s in SEEDS:
            actors[t,p,s] = reconstruct(s,record["policies"][str(s)])
    return actors


def train(folder,tasks):
    stamp = inputs(folder)
    models, utility = c.load(folder), values(c.read(folder))
    panels = {(d,z):c.panel(d,z,models) for d,z in product(split.LEARN,m.MODES)}
    for t,p in product(tasks,m.PROFILES):
        table, law, value = models[1][t], models[2][t], utility[t,p]
        policies = {}
        for seed in SEEDS:
            actor, steps = flow.MYOPIC.copy(), []
            for i,tape,direction in trials(seed):
                d = split.LEARN[i]
                losses = np.empty((2,2))
                for j,z in enumerate(m.MODES):
                    panel = panels[d,z]
                    row,path = base.rollout(panel.base,t,p,tape,table,law,base.SUPERVISED)
                    ref = settle(panel,t,table,value,row,path)
                    for k,sign in enumerate((-1,1)):
                        trial = actor + sign*SCALE*direction
                        row,path = flow.rollout(panel,t,p,tape,table,law,value,trial)
                        losses[k,j] = cost(settle(panel,t,table,value,row,path),ref)
                actor = update(actor,direction,losses)
                steps.append(dict(date=d,tape=tape,losses=losses.tolist()))
            record = dict(steps=steps,actor=actor.round(10).tolist())
            reconstruct(seed,record)
            policies[str(seed)] = record
            print("Learned",t,p,seed,len(steps),flush=True)
        if inputs(folder) != stamp:
            raise ValueError("Changed policy inputs")
        write(folder/f"policy-{t}-{p}.json",dict(inputs=stamp,task=t,profile=p,policies=policies))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=c.ROOT)
    parser.add_argument("--task",choices=m.TASKS)
    args = parser.parse_args()
    train(args.folder,(args.task,) if args.task else m.TASKS)
