"""Check platform rounding against calibration only, never against holdout labels."""
from hashlib import sha256
from itertools import product

import numpy as np

from docs.preference.verify import compare
from src.agent_rl.utility import calibrate as c

UNIT = 1_000_000
# 1e-13 in probability units. Only half-micro ties can have two roundings.
HALF_TOL = 1e-7


def boundary(raw):
    scaled = raw * UNIT
    lower = np.floor(scaled).astype(np.int64)
    return lower, np.abs(scaled - lower - .5) <= HALF_TOL


def fingerprint(micros):
    return sha256(micros.astype("<i4").tobytes()).hexdigest()


def witness(raw, scores):
    """Record just one rounding bit per halfway case, in calibration row order."""
    lower, halfway = boundary(raw)
    micros = np.rint(scores * UNIT).astype(np.int64)
    up = micros[halfway] - lower[halfway]
    assert np.isin(up, [0, 1]).all()
    return dict(size=len(raw), ties=len(up), up=np.packbits(up).tobytes().hex(),
                sha256=fingerprint(micros))


def check(raw, native, labels, fresh, original, proof):
    """Rebuild the entire archived score vector and check native decisions too."""
    lower, halfway = boundary(raw)
    assert proof["size"] == len(raw) and proof["ties"] == int(halfway.sum())
    micros = np.rint(native * UNIT).astype(np.int64)
    assert np.array_equal(native, raw.round(6))
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(proof["up"]), dtype=np.uint8))
    assert len(bits) == (proof["ties"] + 7)//8*8 and not bits[proof["ties"]:].any()
    micros[halfway] = lower[halfway] + bits[:proof["ties"]]
    assert fingerprint(micros) == proof["sha256"]
    archived = micros / UNIT
    compare(original, c.solve(archived, labels, fresh))
    fit = c.solve(native, labels, fresh)
    # A shifted endpoint is admissible only if the selected alert set is identical
    # under both the released threshold and the independently optimized one.
    cut = original["threshold"]
    alarm = archived >= cut
    assert np.array_equal(native >= cut, alarm)
    assert np.array_equal(native >= fit["threshold"], alarm)
    assert abs(fit["threshold"] - cut) <= (1 + HALF_TOL) / UNIT
    for name in ("support", "violation", "feasible"):
        compare(original[name], fit[name])
    return fit


def scores(group, task, path, table, head):
    """Recover the unrounded probability alongside the actual implementation."""
    i = np.arange(len(path.stop))
    j = int(task == "sparse")
    state = group.base.day.observed[i, path.stop]
    prior = .75*group.base.forecasts[i, path.stop, j] + .25*table[state, 0]
    paid = c.model.logit(path.belief) - c.model.logit(prior)
    public = group.predictions[head][i, path.stop, j]
    raw = c.model.rank.sigmoid(c.model.logit(public) + paid)
    native = c.decision(group, task, path, table, head)
    return raw, native


def calibration(models, rules, proofs=None):
    """Use only the four calibration dates. No evidence is added to any model."""
    panels = {(d,z): c.panel(d,z,models) for d,z in product(c.split.CAL,c.m.MODES)}
    _, tables, laws, *_ = models
    output = {}
    for t,p in product(c.m.TASKS,c.m.PROFILES):
        cell = t + "-" + p
        output[cell] = {}
        parts = []
        for i,d in enumerate(c.split.CAL):
            for z in c.m.MODES:
                group = panels[d,z]
                day = group.base.day
                _, path = c.flow.rollout(group.base,t,p,[c.CAL_TAPE,i],tables[t],laws[t],
                                         c.flow.SUPERVISED)
                parts.append([scores(group,t,path,tables[t],h) for h in c.HEADS]
                             + [day.labels[t],day.scored])
        *columns, y, fresh = zip(*parts, strict=True)
        labels, mask = np.concatenate(y), np.concatenate(fresh)
        for h,col in zip(c.HEADS,columns,strict=True):
            raw, native = (np.concatenate(x) for x in zip(*col, strict=True))
            rule = rules[cell][h]
            if proofs is None:
                compare(rule, c.solve(native, labels, mask))
                output[cell][h] = witness(raw, native)
            else:
                output[cell][h] = check(raw, native, labels, mask, rule, proofs[cell][h])
    return output
