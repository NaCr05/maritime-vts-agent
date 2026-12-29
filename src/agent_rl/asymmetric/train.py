"""Hold the previous three neural schedulers fixed while adding soft targets."""
from dataclasses import asdict
from itertools import product

import numpy as np

from ..listwise import stopping as symmetric, train as previous
from ..preference import benchmark as fleet, learning
from . import ranking, replay, stopping

POLICIES = ("greedy", "pairwise", "listwise", "symmetric", "hard_risk", "soft_risk",
            "local_risk", "listwise_risk")


def _parameters(model):
    return {k: v.tolist() for k, v in asdict(model).items()}


def _symmetric(previous_fit, worker, cut=None):
    scores = {(t, tuple(seq), stop, paid): v for (t, seq, stop, paid), v in previous_fit["scores"]}
    return symmetric.wrap(worker, scores, previous_fit["cut"] if cut is None else cut)


def learn(training, task, seed, profile, worker, old):
    # Rebuild the exact unmodified action lists used for the three frozen controls.
    first = previous.collect(training, task, seed, profile, worker)
    gate = _symmetric(old, worker, symmetric.EXPLORATION_CUT)
    second = previous.collect(training, task, seed, profile, gate, 2000)
    models = ranking.fit(first + second, seed)
    if {k: _parameters(v) for k, v in models.items() if k != "soft"} != old["networks"]:
        raise ValueError("Failed to reproduce archived neural rankers")
    table, n = stopping.fit(training, task, profile, worker, seed)
    info = dict(base_slates=len(first), gated_slates=len(second), waits=n, supported=len(table),
                candidates=sum(len(t.x) for t in first + second))
    return models["soft"], table, info


def gate_results(valid, task, profile, worker, table, clear, alert):
    gate = stopping.wrap(worker, table, clear, alert)
    results = []
    for group, tape in zip(valid, previous.VALID_TAPES, strict=True):
        rows, ledger, active = replay.replay(group, profile, task, tape, worker, learning.greedy, gate)
        results.append(dict(**fleet.totals(rows), **ledger, **replay.diagnostics(rows),
                            voluntary=len(active)))
    return dict(clear=clear, alert=alert, days=results)


def select(gates):
    """On the paced greedy reference, protect misses on each validation day.

    Also require no increase in pooled false alarms or total waiting time.
    Disabled early stopping is always a feasible candidate.
    """
    if [(x["clear"], x["alert"]) for x in gates] != list(product(stopping.CLEAR, stopping.ALERT)):
        raise ValueError("Wrong risk grid")
    baseline = gates[0]["days"]

    def score(i):
        row = gates[i]
        days = row["days"]
        if not days or len(days) != len(baseline):
            raise ValueError("Incomplete risk calibration")
        worse = (any(a["miss"] > b["miss"] for a, b in zip(days, baseline, strict=True))
                 or any(sum(a[k] for a in days) > sum(a[k] for a in baseline)
                        for k in ("false_alarm", "ticks")))
        cost = sum(round(a["loss"] * 1000) for a in days)
        return worse, cost, sum(a["ticks"] for a in days), row["clear"], row["alert"]
    return min(range(len(gates)), key=score)


def calibrate(valid, task, profile, worker, old, fitted):
    soft, table, info = fitted
    # Give soft first place exactly the validation rule of the three old networks.
    gate = _symmetric(old, worker)
    history = [dict(parameter=k, **previous.outcome(valid, task, profile, worker, soft.policy(k), gate))
               for k in previous.OFFSETS]
    offset = history[previous.select(history, match=True)]["parameter"]
    gates = [gate_results(valid, task, profile, worker, table, a, b)
             for a, b in product(stopping.CLEAR, stopping.ALERT)]
    chosen = select(gates)
    cuts = [gates[chosen][k] for k in ("clear", "alert")]
    weights = dict(soft=_parameters(soft), offset=offset, cuts=cuts,
                   table=[[list(k), list(v)] for k, v in sorted(table.items())])
    return weights, dict(info, gates=gates, choice=chosen, history=history, offset=offset)


def restore(worker, old, fitted):
    legacy = previous.restore(old, worker)
    table = {(t, tuple(seq), stop, paid): tuple(v) for (t, seq, stop, paid), v in fitted["table"]}
    gate = stopping.wrap(worker, table, *fitted["cuts"])
    soft = ranking.Ranker(**{k: np.asarray(v) for k, v in fitted["soft"].items()})
    rules = dict(greedy=legacy["greedy"], pairwise=legacy["pairwise"],
                 listwise=legacy["listwise"], symmetric=legacy["listwise_stop"],
                 hard_risk=(legacy["rank_sl"][0], gate), soft_risk=(soft.policy(fitted["offset"]), gate),
                 local_risk=(legacy["local_stop"][0], gate),
                 listwise_risk=(legacy["listwise"][0], gate))
    if tuple(rules) != POLICIES:
        raise ValueError("Policy set changed")
    return rules
