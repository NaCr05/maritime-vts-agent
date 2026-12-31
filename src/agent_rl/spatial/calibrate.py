"""Compare three matched staggered-traffic classifiers on the same paid paths."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from ..belief import flow as base, split
from ..concurrent.data import digest
from ..traffic.benchmark import write
from ..utility import benchmark as previous, calibrate as c
from ..world.data import _read
from . import context, data, metrics as m, model

ROOT = context.ROOT
HEADS = ("temporal", "peer", "dual")


def load(folder=ROOT):
    params = _read(folder/"model.json")
    if params["signature"] != model.sources():
        raise ValueError("Changed spatial model inputs")
    return previous.check_lock(), params


def panel(date, models, *, ablate=True, baseline=False):
    records = data.load(date)
    day = c.traffic.prepare(records)
    old, params = models
    base_panel = c.encoder.encode(day,old[0][0])
    local = context.features(records,day)
    predictions = dict(dual=model.predict(records,day,params,local=local))
    if ablate:
        predictions["temporal"] = model.predict(records,day,params,spatial=False)
        predictions["peer"] = model.predict(records,day,params)
    if baseline:
        predictions["prior"] = c.temporal.predict(records,day,old[0][-1])
    return c.Panel(base_panel,predictions)


def signature(folder):
    return dict(model=digest(folder/"model.json"), source=digest(__file__),
                previous=digest(previous.ROOT/"lock.json"), dates=list(split.CAL),
                coverage={d:digest(ROOT/"context"/f"{d}.csv") for d in split.CAL},
                heads=list(HEADS), target=m.TARGET, cap=m.FPR_CAP, tape=c.CAL_TAPE)


def fit(models):
    panels = [panel(d,models) for d in split.CAL]
    _,tables,laws,*_ = models[0][0]
    rules = {}
    for t,p in product(m.TASKS,m.PROFILES):
        samples = []
        for i,group in enumerate(panels):
            day = group.base.day
            _,path = base.rollout(group.base,t,p,[c.CAL_TAPE,i],tables[t],laws[t],base.SUPERVISED)
            samples.append([c.decision(group,t,path,tables[t],a) for a in HEADS]
                           + [day.labels[t],day.scored])
        *xs,y,new = [np.concatenate(v) for v in zip(*samples,strict=True)]
        rules[t+"-"+p] = {a:c.solve(x,y,new) for a,x in zip(HEADS,xs,strict=True)}
    return rules


def read(folder=ROOT):
    artifact = _read(folder/"calibration.json")
    if artifact["signature"] != signature(folder):
        raise ValueError("Changed calibration inputs")
    return artifact["rules"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=ROOT)
    folder = parser.parse_args().folder
    stamp = signature(folder)
    rules = fit(load(folder))
    if signature(folder) != stamp:
        raise ValueError("Calibration inputs changed")
    write(folder/"calibration.json",dict(signature=stamp,rules=rules))
    for k,v in rules.items():
        print(k,[(a,w["threshold"],w["feasible"]) for a,w in v.items()])
