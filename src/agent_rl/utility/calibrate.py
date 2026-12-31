"""Global operating points for two populations, from disjoint calibration days only."""
import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from ..belief import benchmark as prior, flow, model, split
from ..concurrent.data import digest
from ..recurrent import encoder
from ..traffic import prior as traffic
from ..traffic.benchmark import write
from ..world.data import _read
from . import data, metrics as m, temporal

ROOT = data.ROOT
HEADS = ("gru", "plain", "dual")
CAL_TAPE = 1024
BUFFER = .02
SHORTFALL_PRICE = 3.


@dataclass(frozen=True)
class Panel:
    base: encoder.Panel
    predictions: dict


def panel(date, mode, models):
    records = data.load(date, mode)
    day = traffic.prepare(records)
    base = encoder.encode(day, models[0])
    x = {a: temporal.predict(records, day, models[-1], zone=a == "dual")
         for a in ("plain", "dual")}
    x["gru"] = base.forecasts[:, :, :2].round(7)
    return Panel(base, x)


def load(folder=ROOT):
    params = _read(folder/"temporal.json")
    if params["signature"] != temporal.sources():
        raise ValueError("Temporal training inputs changed")
    return (*prior.read_lock(), params)


def decision(panel, task, path, table, head):
    """Transfer only delivered log likelihoods, never the free GRU prior, across heads."""
    d = panel.base.day
    i = np.arange(len(path.stop))
    j = int(task == "sparse")
    state = d.observed[i, path.stop]
    public = .75*panel.base.forecasts[i, path.stop, j] + .25*table[state, 0]
    paid = model.logit(path.belief) - model.logit(public)
    score = panel.predictions[head][i, path.stop, j]
    return model.rank.sigmoid(model.logit(score) + paid).round(6)


def solve(scores, labels, fresh):
    """Exhaust all distinct deterministic thresholds, treating ties as one block.

    Infeasibility stays visible. Minimize the largest weighted violation before
    optimizing specificity with a two-point recall cushion when there is room.
    """
    x, y, mask = map(np.asarray, (scores, labels, fresh))
    if (x.ndim != 1 or x.shape != y.shape or y.shape != mask.shape or not x.size
            or y.dtype != bool or mask.dtype != bool or not np.all((0 <= x) & (x <= 1))):
        raise ValueError("Invalid calibration inputs")
    thresholds = np.unique(np.r_[0., x, 1.])
    rates = {}
    for name, group in (("new", mask), ("background", ~mask)):
        pos, neg = np.sort(x[group & y]), np.sort(x[group & ~y])
        if not len(pos) or not len(neg):
            raise ValueError("Both classes required for calibration")
        miss = np.searchsorted(pos, thresholds, side="left")
        fp = len(neg) - np.searchsorted(neg, thresholds, side="left")
        rates[name] = (miss / len(pos), fp / len(neg), len(pos), len(neg))
    fnr = np.maximum(*(v[0] for v in rates.values()))
    fpr = np.maximum(*(v[1] for v in rates.values()))
    violation = np.maximum(SHORTFALL_PRICE*np.maximum(fnr-(1-m.TARGET), 0),
                           np.maximum(fpr-m.FPR_CAP, 0))
    violation[violation < m.EPS] = 0
    cushion = np.maximum(fnr-(1-m.TARGET-BUFFER), 0).round(12)
    i = np.lexsort((-thresholds, fnr, fpr, cushion, violation))[0]
    stats = {g: dict(positives=n, negatives=k, fnr=float(a[i]), fpr=float(b[i]))
             for g,(a,b,n,k) in rates.items()}
    return dict(threshold=float(thresholds[i]), feasible=bool(violation[i] == 0),
                violation=float(violation[i]), support=stats, candidates=len(thresholds))


def fit(models):
    panels = {(d,z): panel(d,z,models) for d,z in product(split.CAL, m.MODES)}
    _, tables, laws, *_ = models
    rules = {}
    for t,p in product(m.TASKS, m.PROFILES):
        samples = []
        for i,d in enumerate(split.CAL):
            for z in m.MODES:
                group = panels[d,z]
                day = group.base.day
                _, path = flow.rollout(group.base,t,p,[CAL_TAPE,i],tables[t],laws[t],
                                       flow.SUPERVISED)
                samples.append([decision(group,t,path,tables[t],a) for a in HEADS]
                               + [day.labels[t],day.scored])
        *scores, y, fresh = [np.concatenate(v) for v in zip(*samples,strict=True)]
        rules[t+"-"+p] = {k:solve(x,y,fresh) for k,x in zip(HEADS,scores,strict=True)}
    return rules


def signature(folder):
    return dict(model=digest(folder/"temporal.json"), source=digest(__file__),
                baseline=digest(prior.ROOT/"lock.json"), dates=list(split.CAL),
                target=m.TARGET, cap=m.FPR_CAP)


def read(folder=ROOT):
    artifact = _read(folder/"calibration.json")
    if artifact["signature"] != signature(folder):
        raise ValueError("Changed calibration inputs")
    return artifact["rules"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=ROOT)
    folder = parser.parse_args().folder
    version = signature(folder)
    result = fit(load(folder))
    if version != signature(folder):
        raise ValueError("Inputs changed during calibration")
    write(folder/"calibration.json",dict(signature=version,rules=result))
    for k,v in result.items():
        print(k,[(h,r["feasible"],round(r["threshold"],5)) for h,r in v.items()])
