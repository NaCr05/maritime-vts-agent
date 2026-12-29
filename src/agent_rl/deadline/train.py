"""Select a deadline-aware policy using historical panels only."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import chain
import json

from ..concurrent.env import BUCKETS, queues
from ..cvar import control, data as previous, objective, returns
from ..world import data as history
from ..world.limits import LIMITS
from . import baseline, gain, policy, sim

PROFILES = ("tight", "medium")
TRAIN = ("2026-01-24", "2026-02-03", "2026-02-08")
CALIBRATE = "2026-03-24"
VALID = ("2026-04-07", "2026-04-22", "2026-05-04")
TAPES = (5101, 5113, 5119)
# FP, marginal delay scale, query, tail multiplier, extra miss, hinge threshold.
# Monetary weights use thousandths. Only these development candidates compete.
MENU = {
    "slow": (
        (0, 10, 70, .05, 0, 1080),
        (180, 14, 90, .04, 350, 1080),
        (260, 20, 125, .06, 700, 1080),
        (130, 24, 140, .04, 500, 1080),
        (220, 35, 110, .07, 950, 1080),
        (310, 40, 160, .05, 1350, 1080),
        (260, 8, 75, .02, 250, 1080),
        (360, 6, 70, .03, 420, 1080)),
    "sparse": (
        (0, 24, 55, .06, 0, 1100),
        (0, 40, 80, .09, 500, 1100),
        (180, 52, 95, .12, 1250, 1100),
        (300, 66, 120, .14, 2300, 1100),
        (380, 84, 130, .16, 3600, 1100),
        (450, 108, 155, .12, 4500, 1100),
        (60, 62, 105, .13, 2100, 1100),
        (60, 78, 100, .13, 2900, 1100)),
}


@dataclass
class Sample:
    train: list
    calibration: list
    dynamics: list
    valid: list


def sample(task, seed, smoke):
    def load(day):
        records = (history if day in history.SHA else previous).load(day)
        return records[:140] if smoke else records

    days = [load(d) for d in TRAIN]
    return Sample(
        list(gain.traces(chain.from_iterable(days), task, seed)),
        list(gain.traces(load(CALIBRATE), task, seed)),
        queues(days[0]),
        [(queues(load(day)), tape) for day, tape in zip(VALID, TAPES, strict=True)])


def references(valid, task, ref):
    scores = {}
    for k in PROFILES:
        def evaluate(name):
            return control.average([control.measure(baseline.run(g, task, tape, k, name, ref))
                                    for g, tape in valid])
        scores[k] = dict(fnr=evaluate("task_cvar")["fnr"], cvar=evaluate("residual")["cvar"])
    return scores


@dataclass
class Model:
    raw: object
    head: gain.Head
    act: object
    future: dict
    prices: objective.Prices
    digest: str


def build(solver, supervisor, samples, task, seed, prices, *, flat=False, direct=False):
    tables = solver.solve(prices, flat)
    raw = policy.worker(tables, supervisor)
    head = gain.fit(gain.pairs(samples.train, raw, task, prices, flat),
                    gain.pairs(samples.calibration, raw, task, prices, flat))
    act = gain.adjust(raw, head, direct=direct)
    model = returns.dynamics(samples.dynamics, act, task, seed)
    plans = {k: returns.plan(model, BUCKETS[k]) for k in PROFILES}
    stamp = sha256(returns.fingerprint(tables, {}, model, plans.values()).encode())
    for key, stats in sorted(head.cells.items()):
        stamp.update(repr((key, stats)).encode())
    stamp.update(json.dumps(head.calibration, sort_keys=True).encode())
    return Model(raw, head, act, plans, prices, stamp.hexdigest())


def evaluate(valid, task, profile, m):
    return control.average([
        control.measure(row for group in groups
                        for row in sim.replay(group, task, tape, profile, m.act, m.future[profile]))
        for groups, tape in valid])


def rank(row, ref, task):
    """Prefer joint eligibility, then minimize the weighted constraint gap."""
    missed = max(0., row["fnr"] - ref["fnr"])
    excess = (2 * missed + max(0., row["fpr"] - LIMITS[task][0])
              + .2 * max(0., row["cvar"] / ref["cvar"] - 1))
    cost = row["loss"] + .5 * row["fnr"] + .006 * row["delay"] + .12 * row["queries"]
    return excess > 0, excess, cost


def fit(train, task, seed, ref, *, smoke=False):
    solver = policy.Solver(train, task, seed)
    samples = sample(task, seed, smoke)
    reference = references(samples.valid, task, ref)
    best, history = {}, []
    for i, args in enumerate(MENU[task][:2] if smoke else MENU[task]):
        p = objective.Prices(*args)
        m = build(solver, ref.clock[0], samples, task, seed, p)
        scores = {k: evaluate(samples.valid, task, k, m) for k in PROFILES}
        history.append(dict(prices=asdict(p), digest=m.digest, scores=scores))
        for k, row in scores.items():
            priority = rank(row, reference[k], task)
            if k not in best or priority < best[k][0]:
                best[k] = priority, i, m

    policies, checks = {}, {}
    for i in sorted({idx for _, idx, _ in best.values()}):
        active = next(m for _, idx, m in best.values() if idx == i)
        for name, kwargs in (("deadline", {}), ("one_stage", dict(direct=True)),
                             ("flat_time", dict(flat=True))):
            variant = (build(solver, ref.clock[0], samples, task, seed, active.prices, **kwargs)
                       if kwargs else active)
            for k in PROFILES:
                if best[k][1] == i:
                    policies[k, name] = variant
                    checks.setdefault(k, {})[name] = variant.digest
    stamp = dict(task=task, seed=seed, reference=reference, history=history,
                 selected={k: v[1] for k, v in best.items()}, models=checks)
    return policies, stamp
