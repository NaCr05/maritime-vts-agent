"""Partial pooling of spatial log-odds corrections before any paid replies."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from ..belief import flow, model
from ..concurrent.data import digest
from ..nprank.rank import sigmoid
from ..spatial import calibrate as spatial, metrics
from ..traffic import prior
from ..traffic.benchmark import write
from ..utility import calibrate as heads
from ..world.data import _read
from . import data

ROOT = data.ROOT
HEADS = ("global", "dual")
TASKS = ("slow", "sparse")  # frozen spatial output order
PROFILES = tuple(metrics.PROFILES)
MAX_SHIFT = 1.5
GRID_PENALTY = 16.
SHARED_PENALTY = 8.
FEATURES = ("intercept", "active_q", "density_q", "previous_q", "lost_q",
            "active_d", "density_d", "previous_d", "lost_d", "empty_q", "empty_d",
            "low_density_q", "low_density_d", "age_density_q", "age_density_d",
            "public_count", "public_silent")


def design(zones, day, local):
    """One row per vessel and age. No labels, identity flags or paid channel."""
    n = len(zones)
    local = np.asarray(local, float)
    if (local.shape != (n, 8) or not np.all((0 <= local) & (local <= 1))
            or day.observed.shape != (n, 6) or day.arrival.shape != (n,)):
        raise ValueError("Invalid coverage panel")
    # Actual UTC tick, not the age within a peer's window. Public streams last
    # six ticks regardless of when service ends, as in the frozen predictor.
    _, cell = np.unique(zones, return_inverse=True)
    tick = np.arange(6)
    key = 144*cell[:, None] + day.arrival[:, None] + tick
    dark = (day.observed // prior.KINDS) % 3 == 0
    count = np.bincount(key.ravel())[key] - 1
    silent = np.bincount(key.ravel(), dark.ravel())[key] - dark
    density = local[:, [1, 5]]
    static = np.column_stack((np.ones(n), local, local[:, [0, 4]] == 0,
                              np.maximum(0., .5-density)))
    x = np.empty((n, 6, len(FEATURES)))
    x[:, :, :-4] = static[:, None, :]
    x[:, :, -4:-2] = density[:, None, :] * (tick[None, :, None]/5)
    x[:, :, -2] = np.minimum(1., np.log1p(count)/6)
    x[:, :, -1] = silent/(count+8)
    return x


def estimate(x, zones, probabilities, labels):
    """Ridge logistic regression with a fixed spatial logit offset.

    Each vessel has unit weight over the six prefixes. Eliminate the diagonal
    grid block in the Newton system instead of expanding a dense one-hot table.
    """
    n = len(zones)
    p, y = np.asarray(probabilities), np.asarray(labels)
    if (x.shape != (n, 6, len(FEATURES)) or not np.isfinite(x).all()
            or p.shape != (n, 6) or not np.all((0 <= p) & (p <= 1))
            or y.shape != (n,) or y.dtype != bool or not 0 < y.sum() < n):
        raise ValueError("Invalid training panel")
    keys, ids = np.unique(zones, return_inverse=True)
    ids = ids.repeat(6)
    a = x.reshape(n*6, -1)
    offset, y = model.logit(p).ravel(), y.repeat(6)
    beta, region = np.zeros(a.shape[1]), np.zeros(len(keys))
    penalty = np.full_like(beta, SHARED_PENALTY)
    penalty[0] = .5
    for _ in range(30):
        pred = sigmoid(offset + a @ beta + region[ids])
        grad = (pred-y)/6
        weight = pred*(1-pred)/6
        g = a.T @ grad + penalty*beta
        h = np.bincount(ids, grad) + GRID_PENALTY*region
        block = np.bincount(ids, weight) + GRID_PENALTY
        aw = weight[:, None]*a
        cross = np.stack([np.bincount(ids, col) for col in aw.T])
        reduced = a.T @ aw + np.diag(penalty) - (cross/block) @ cross.T
        step = np.linalg.solve(reduced, g - cross @ (h/block))
        grid_step = (h - cross.T @ step)/block
        size = max(np.max(abs(step)), np.max(abs(grid_step)))
        if size < 1e-9:
            break
        # Bound movement of each logit, even under severe source mismatch.
        damping = max(1., np.max(abs(a @ step + grid_step[ids])))
        beta -= step/damping
        region -= grid_step/damping
    else:
        raise ValueError("Coverage fit did not converge")
    return dict(n=n, features=list(FEATURES), beta=beta.round(10).tolist(),
                grid=dict(zip(keys.tolist(), region.round(10).tolist(), strict=True)))


def adjust(x, zones, probabilities, mapping):
    """A common threshold on shifted logits implies a coverage-specific cut."""
    if mapping["features"] != list(FEATURES):
        raise ValueError("Changed coverage columns")
    grid = np.array([mapping["grid"].get(z, 0.) for z in zones])
    shift = (x * np.asarray(mapping["beta"])).sum(2) + grid[:, None]
    if not np.isfinite(shift).all():
        raise ValueError("Nonfinite calibration offset")
    return sigmoid(model.logit(probabilities) + np.clip(shift, -MAX_SHIFT, MAX_SHIFT))


def load(folder=ROOT):
    """The spatial predictor always comes from the previous release."""
    return spatial.load()


def _public(date, models):
    records = data.load(date)
    day = prior.prepare(records)
    zones = heads.temporal._zones(records, day)
    local = data.features(records, day)
    raw = spatial.model.predict(records, day, models[1], local=local)
    return day, zones, design(zones, day, local), raw


def panel(date, models, rules=None):
    day, zones, x, raw = _public(date, models)
    base = heads.encoder.encode(day, models[0][0][0])
    if rules is None:
        return heads.Panel(base, {"global": raw, "dual": raw})
    adjusted = []
    for j, task in enumerate(TASKS):
        mapping = rules[task+"-"+PROFILES[0]]["dual"]["mapping"]
        adjusted.append(adjust(x, zones, raw[:, :, j], mapping))
    return heads.Panel(base, {"global": raw, "dual": np.stack(adjusted, axis=2)})


def fit(models):
    if set(data.TRAIN) & set(data.CAL) or (set(data.TRAIN) | set(data.CAL)) & (
            set(data.LEARN) | set(data.VALID) | set(data.DAYS)):
        raise ValueError("Calibration date leakage")
    days, grids, features, raw = zip(*(_public(d, models) for d in data.TRAIN), strict=True)
    x, zones, scores = map(np.concatenate, (features, grids, raw))
    rules = {}
    for j, task in enumerate(TASKS):
        labels = np.concatenate([day.labels[task] for day in days])
        mapping = estimate(x, zones, scores[:, :, j], labels)
        for profile in PROFILES:
            rules[task+"-"+profile] = {"dual": {"mapping": mapping}, "global": {}}
    del days, grids, features, raw, x, zones, scores
    panels = [panel(d, models, rules) for d in data.CAL]
    _, tables, laws, *_ = models[0][0]
    for task, profile in product(TASKS, PROFILES):
        samples = []
        for i, group in enumerate(panels):
            day = group.base.day
            _, path = flow.rollout(group.base, task, profile, [heads.CAL_TAPE, i],
                                   tables[task], laws[task], flow.SUPERVISED)
            samples.append([heads.decision(group, task, path, tables[task], h) for h in HEADS]
                           + [day.labels[task], day.scored])
        *xs, y, fresh = [np.concatenate(v) for v in zip(*samples, strict=True)]
        for head, scores in zip(HEADS, xs, strict=True):
            result = heads.solve(scores, y, fresh)
            if not 0 < result["threshold"] < 1:
                raise ValueError("Degenerate calibration cutoff")
            rules[task+"-"+profile][head].update(result)
    return rules


def signature():
    return dict(source=digest(__file__), predictor=digest(spatial.ROOT/"model.json"),
                previous=digest(spatial.ROOT/"lock.json"), train=list(data.TRAIN),
                calibration=list(data.CAL), inputs=data.signature(tuple(data.TRAIN)+tuple(data.CAL)),
                tape=heads.CAL_TAPE, target=metrics.TARGET, cap=metrics.FPR_CAP)


def read(folder=ROOT):
    obj = _read(folder/"calibration.json")
    if obj["signature"] != signature():
        raise ValueError("Changed calibration inputs")
    rules = obj["rules"]
    for t in TASKS:
        values = [rules[t+"-"+p]["dual"]["mapping"] for p in PROFILES]
        if any(v != values[0] for v in values):
            raise ValueError("Inconsistent calibration across budgets")
    return rules


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    folder = parser.parse_args().folder
    stamp = signature()
    rules = fit(load(folder))
    if signature() != stamp:
        raise ValueError("Calibration inputs changed")
    write(folder/"calibration.json", dict(signature=stamp, rules=rules))
    for key, group in read(folder).items():
        print(key, [(k, v["threshold"], v["feasible"]) for k, v in group.items()])
