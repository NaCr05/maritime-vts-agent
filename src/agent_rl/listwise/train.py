"""Matched roll-ins, grouped objectives and calibration on disjoint days."""
from dataclasses import asdict
from itertools import chain

import numpy as np

from ..preference import benchmark as previous, learning
from . import ranking, stopping

POLICIES = ("greedy", "pairwise", "rank_sl", "listwise", "rank_sl_stop", "local_stop",
            "listwise_stop")
OFFSETS = (-1.5, -1., -.75, -.5, -.25, -.125, -.05, 0., .025, .05, .075,
           .1, .15, .2, .25, .3, .4, .5, .625, .75, 1., 1.25, 1.5, 2., 3.)
ACTIVE_TARGET = .75
TOLERANCE = .05
VALID_TAPES = (19101, 19117)


def collect(training, task, seed, profile, worker, shift=0):
    return list(chain.from_iterable(learning.collect(
        group, profile, task, 16100 + seed + i + shift, worker, 17100 + seed + i + shift)
        for i, group in enumerate(training)))


def learn(training, task, seed, profile, worker, *, original=None, smoke=False):
    if original is None:
        original = collect(training, task, seed, profile, worker)
    # Refit the preceding Bradley-Terry baseline without using its later
    # validation thresholds. Both sets of roll-ins are training-only.
    pairwise = learning.learn(original)["preference"]
    scores, n = stopping.fit(training, task, profile, worker, seed)
    gate = stopping.wrap(worker, scores, stopping.EXPLORATION_CUT)
    extra = collect(training, task, seed, profile, gate, 2000)
    combined = original + extra
    models = ranking.fit(combined, seed, epochs=3 if smoke else ranking.EPOCHS)
    info = dict(waits=n, supported=len(scores), base_slates=len(original), gated_slates=len(extra),
                candidates=sum(len(t.x) for t in combined),
                later_effects=sum(int(np.ptp(t.later) > 0) for t in combined))
    return (scores, pairwise, models), info


def outcome(valid, task, profile, worker, policy, gate=None):
    rows, required, exits = [], 0, 0
    for group, tape in zip(valid, VALID_TAPES, strict=True):
        r, stats = stopping.replay(group, profile, task, tape, worker, policy, gate)
        rows.extend(r)
        required += stats["mandatory"]
        exits += stats["exits"]
    v = previous.totals(rows)
    n = v["n"]
    fnr = v["miss"] / max(1, v["positive"])
    fpr = v["false_alarm"] / max(1, n - v["positive"])
    return dict(active=round(1 - required / v["queries"], 8), exits=exits,
                score=round(fnr + fpr + (v["loss"] + .04 * v["ticks"]) / n, 8),
                fnr=round(fnr, 8), fpr=round(fpr, 8), delay=round(10 * v["ticks"] / n, 8))


def select(history, *, match):
    """Prefer validation active share in the target band, then task utility."""
    def key(i):
        v = history[i]
        gap = max(0., abs(v["active"] - ACTIVE_TARGET) - TOLERANCE) if match else 0.
        return round(gap, 8), v["score"], abs(v["parameter"])
    return min(range(len(history)), key=key)


def calibrate(valid, task, profile, worker, fitted):
    (scores, pairwise, models), info = fitted
    # One common exit gate, calibrated using only the greedy quoting policy.
    gates = [dict(parameter=cut, **outcome(valid, task, profile, worker, learning.greedy,
                                           stopping.wrap(worker, scores, cut)))
             for cut in stopping.CUTS]
    selected = select(gates, match=False)
    cut = gates[selected]["parameter"]
    gate = stopping.wrap(worker, scores, cut)
    offsets, histories = {}, {}
    for name in ("pairwise", *ranking.MODES):
        previous_rule = name == "pairwise"
        grid = learning.OFFSETS["preference"] if previous_rule else OFFSETS
        history = []
        for offset in grid:
            policy = (learning.policy(pairwise, offset) if previous_rule
                      else models[name].policy(offset))
            result = outcome(valid, task, profile, worker, policy, None if previous_rule else gate)
            history.append(dict(parameter=offset, **result))
        histories[name] = history
        offsets[name] = history[select(history, match=not previous_rule)]["parameter"]
    payload = dict(cut=cut, scores=[[list(k), v] for k, v in sorted(scores.items())],
                   offsets=offsets, pairwise=pairwise.tolist(),
                   networks={m: {k: v.tolist() for k, v in asdict(obj).items()}
                             for m, obj in models.items()})
    return payload, dict(info, cut=cut, offsets=offsets, gates=gates, history=histories)


def restore(payload, worker):
    """On/off pairs share exactly the same neural scores and deferral offset."""
    scores = {(t, tuple(seq), stop, reply): v for (t, seq, stop, reply), v in payload["scores"]}
    gate = stopping.wrap(worker, scores, payload["cut"])
    offsets = payload["offsets"]
    models = {m: ranking.Ranker(**{k: np.array(v) for k, v in d.items()})
              for m, d in payload["networks"].items()}
    policies = {m: models[m].policy(offsets[m]) for m in ranking.MODES}
    pair = learning.policy(np.array(payload["pairwise"]), offsets["pairwise"])
    return {"greedy": (learning.greedy, None), "pairwise": (pair, None),
            "rank_sl": (policies["rank_sl"], None), "listwise": (policies["listwise"], None),
            "rank_sl_stop": (policies["rank_sl"], gate), "local_stop": (policies["local"], gate),
            "listwise_stop": (policies["listwise"], gate)}
