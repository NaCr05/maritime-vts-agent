"""Exchange shared tokens between simultaneous requests before executing any calls."""
from collections import deque
from dataclasses import dataclass
from itertools import combinations
from random import Random

import numpy as np

from ..concurrent.env import LAST, SETTLEMENT
from ..credit.queue import Queue, _branch
from ..stream.env import DEADLINE

WIDTH = 3
STEPS = DEADLINE + 1
LAST_ENTRY = 11  # Public intake schedule, identical in all panels.


def options(q):
    """Empty is the implicit origin. Never reach past the legal shortlist."""
    pool = range(min(WIDTH, len(q.order)))
    return tuple(s for n in range(1, q.limit + 1) for s in combinations(pool, n))


def prioritize(q, grants):
    if grants and grants not in options(q):
        raise ValueError("Invalid exchange")
    head = [q.order[i] for i in grants]
    q.order = head + [i for i in q.order if i not in head]


def snapshot(o):
    """Compress loads without exposing identities, coordinates or future traffic."""
    return (1., max(0, LAST_ENTRY - o.now) / 4,
            o.period / 6, 1 - (o.now % o.period) / o.period, o.tokens / 2,
            min(o.active, 20) / 20, min(o.arrivals, 10) / 10, min(o.demand, 6) / 6,
            min(o.urgent, 6) / 6, min(o.calls, 3) / 3,
            min(2., o.waits / max(1, o.active)), o.waits < o.active)


def _history(w, c):
    replies = dict(w.paid)
    steps = []
    for t, signal in enumerate(w.signals):
        r = replies.get(t)
        evidence = (signal == 1, signal == 2, signal == 3, r == 0, (r or 0) / 72)
        steps.append(evidence)
    pad = [(0.,) * 5] * (STEPS - len(steps))
    offer = (min(c.value, 2.), max(-1., min(1., c.raw / 1000)),
             c.fallback == "W", c.stop == "A", len(steps) / STEPS)
    return pad + steps, offer


def encode(q, history, actions):
    """[action, time, feature]. The proposed subset is encoded only at the last tick."""
    features = []
    for i in q.order[:WIDTH]:
        features.append(_history(q.active[i], q.choices[i]))
    pre = list(history)
    states = [(0.,) * len(pre[-1])] * (STEPS - len(pre)) + pre
    size = len(states[0])
    x = np.zeros((len(actions), STEPS, size + 21 * WIDTH))
    x[:, :, :size] = states
    for rank, (steps, offer) in enumerate(features):
        x[:, :, size:size + 5] = steps
        x[:, -1, size + 5:size + 10] = offer
        granted = np.array([rank in s for s in actions])
        x[:, -1, size + 10] = granted
        # Candidate-conditioned history also gives ridge the same interactions.
        x[granted, :, size + 11:size + 21] = x[granted, :, size:size + 10]
        size += 21
    return x


@dataclass(frozen=True)
class Sample:
    x: np.ndarray
    returns: np.ndarray
    best: int  # -1 means that keeping the tokens dominates all purchases
    contest: bool
    swap: bool


def counterfactual(q, history, actions):
    """One-step policy improvement with coupled six-tick continuations.

    All forks use the same current queue, future arrivals, worker and keyed
    failures. A denial today can still buy later. The delayed loss is scored
    only after resolving both current actors and the newly admitted cohort.
    """
    x = encode(q, history, actions)
    focal = q.active[q.order[0]].record.case_id
    states, base = _branch(q, focal, 0)
    y = []
    for s in actions:
        fork = q.fork()
        prioritize(fork, s)
        future, cost = _branch(fork, focal, len(s))
        current = sum(base[:2]) - sum(cost[:2])
        later = base[2] - cost[2]
        # Auxiliary prediction targets, never inference features.
        changes = [.1 * (grant[j] - deny[j])
                   for grant, deny in zip(future, states, strict=True) for j in (0, 1, 6)]
        y.append((current, later, *changes))
    returns = np.round(y, 8)
    gain = returns[:, :2].sum(axis=1).round(8)
    best = int(gain.argmax()) if gain.max() > 0 else -1
    swap = best >= 0 and actions[best] != tuple(range(len(actions[best])))
    return Sample(x, returns, best, len(q.order) > 1, swap)


def collect(groups, task, tape, profile, act, seed):
    rng = Random(seed)
    for group in groups:
        q = Queue(group, task, tape, profile, act)
        history = deque(maxlen=STEPS)
        for now in range(7, LAST + 1):
            q.propose(now, q.arrive(now))
            history.append(snapshot(q.obs))
            if q.limit:
                actions = options(q)
                yield counterfactual(q, history, actions)
                # Include replace, withhold, and keep-order roll-ins.
                s = (rng.choice(((), *actions)) if rng.random() < .5
                     else tuple(range(q.limit)))
                prioritize(q, s)
                q.step(len(s))
            elif q.active:
                q.step(0)
            if not q.active and q.ledger.seen == len(group):
                break


@dataclass
class Counts:
    auctions: int = 0
    contests: int = 0
    granted: int = 0
    swaps: int = 0
    withheld: int = 0

    def record(self, q, grants):
        self.auctions += 1
        self.contests += len(q.order) > 1
        self.granted += len(grants)
        self.swaps += grants != tuple(range(len(grants)))
        self.withheld += q.limit - len(grants)


def replay(groups, task, tape, profile, act, choose, counts):
    """Batch across independent zones, with a barrier before all same-tick queries."""
    live = [(Queue(g, task, tape, profile, act), deque(maxlen=STEPS)) for g in groups]
    pending = [[] for _ in range(LAST + SETTLEMENT + 1)]
    for now in range(7, LAST + SETTLEMENT + 1):
        for w in pending[now]:
            yield w.settle(task, now)
        if not live:
            continue
        if now > LAST:
            raise ValueError("Incomplete queue")
        auctions, inputs = [], []
        for q, history in live:
            q.propose(now, q.arrive(now))
            history.append(snapshot(q.obs))
            if q.limit:
                actions = options(q)
                auctions.append(actions)
                inputs.append(encode(q, history, actions))
        decisions = iter(choose(np.concatenate(inputs), auctions) if auctions else ())
        remaining = []
        for q, history in live:
            if q.active:
                grants = next(decisions) if q.limit else ()
                if q.limit:
                    counts.record(q, grants)
                    prioritize(q, grants)
                for w in q.step(len(grants)):
                    pending[w.record.arrival + SETTLEMENT].append(w)
            if q.active or q.ledger.seen < len(q.group):
                remaining.append((q, history))
        if next(decisions, None) is not None:
            raise ValueError("Unmatched decision")
        live = remaining
