"""Branch the concurrent simulator on grants, never on a future observation."""
from copy import copy
from random import Random

import numpy as np

from ..concurrent.env import BUCKETS, DEADLINE, LAST, SETTLEMENT, Window, refill
from .dynamics import LEVELS, Trial, grants, state


class Forecast:
    """Compare two predictions on exactly the same held-out decisions."""

    def __init__(self, model):
        self.count = 0
        self.scores = np.zeros((2, 2))
        self.lookup = []
        for p in (model.conditional, model.pooled):
            self.lookup.append(((p ** 2).sum(axis=-1) + 1, p, p @ (np.arange(LEVELS) // 2)))

    def add(self, slot, observed):
        self.count += 1
        for i, (constant, p, expected) in enumerate(self.lookup):
            self.scores[i, 0] += constant[slot] - 2 * p[slot][observed]
            self.scores[i, 1] += abs(expected[slot] - observed // 2)

    def report(self):
        a, b = self.scores / max(self.count, 1)
        return dict(events=self.count, action_brier=a[0], pooled_brier=b[0],
                    action_mae=a[1], pooled_mae=b[1]) if self.count else dict(
                        events=0, action_brier=None, pooled_brier=None, action_mae=None, pooled_mae=None)


def _branch(active, bids, fallback, worker, tape):
    """Record survivors after each feasible prefix of a *single* ranked auction.

    Counterfactual copies never modify the actual ledger. A failure is keyed
    by ship, tick and tape, so common calls get identical results.
    """
    survivors = [fallback.count("W")]
    for _, i in bids[:2]:
        fork = copy(active[i])
        fork.query(tape)
        after = worker(fork.signals, fork.paid).fallback
        survivors.append(survivors[-1] + int(after == "W") - int(fallback[i] == "W"))
    return tuple(survivors)


def replay(queue, task, tape, profile, worker, future=None, *, explore=None, forecast=None):
    """Training collects all one-step branches, evaluation executes one action.

    The real scheduler receives only the current load, bids, clock and balance.
    Delayed labels are used for accounting after settlement.
    """
    bucket = BUCKETS[profile]
    if explore is not None and (bucket or future is not None or forecast is not None):
        raise ValueError("Interventions belong only to uncapped training")
    if forecast is not None and not bucket:
        raise ValueError("No scheduling forecast without a budget")
    left = bucket[0] if bucket else 0
    waiting, pending = [], [[] for _ in range(145)]
    cursor = 0
    previous = probe = None
    for now in range(7, 145):
        for w in pending[now]:
            yield w.settle(task, now)
        if now > LAST:
            continue
        if bucket:
            left = refill(bucket, now, left)
        start = cursor
        while cursor < len(queue) and queue[cursor].arrival == now:
            waiting.append(Window(queue[cursor]))
            cursor += 1
        arrivals = cursor - start
        z = state(len(waiting), arrivals)
        if probe is not None:
            forecast.add(probe, z)
            probe = None
        if previous is not None:
            load, amounts, survivors = previous
            explore[1].append(Trial(load, amounts, tuple(state(n + arrivals, arrivals)
                                                         for n in survivors)))
        if not waiting and explore is None:
            continue
        bids, free = [], []
        for i, w in enumerate(waiting):
            w.reveal(now, len(waiting))
            bid = worker(w.signals, w.paid)
            free.append(bid.fallback)
            if bid.value is not None:
                bids.append((bid.value, i))
        bids.sort(key=lambda b: -b[0])
        amounts = tuple(b[0] for b in bids)
        demand = min(2, len(bids))
        if explore is not None:
            previous = z, amounts, _branch(waiting, bids, free, worker, tape)
            spend = explore[0].randrange(demand + 1)
        else:
            if not bucket:
                raise ValueError("Use the original guarded policy for unlimited evaluation")
            cost = future[now, z, demand, left] if future is not None else None
            spend = grants(amounts, left, cost)
            if forecast is not None and now < LAST and left and demand:
                probe = z, demand, spend
            left -= spend
        for _, i in bids[:spend]:
            w = waiting[i]
            w.query(tape)
            reply = worker(w.signals, w.paid)
            if reply.value is not None:
                raise ValueError("Second call at one tick")
            free[i] = reply.fallback
        for _, i in bids[spend:]:
            waiting[i].denied += 1
        next_queue = []
        for w, action in zip(waiting, free):
            w.path += action
            if action == "W" and len(w.signals) <= DEADLINE:
                next_queue.append(w)
            elif action in ("A", "C"):
                pending[w.record.arrival + SETTLEMENT].append(w)
            else:
                raise ValueError("Invalid concurrent action")
        waiting = next_queue
    if waiting or cursor != len(queue):
        raise ValueError("Incomplete or unsorted queue")


def interventions(groups, worker, task, seed):
    """Randomized training roll-ins plus all feasible one-step interventions."""
    rows = []
    explore = Random(seed), rows
    for group in groups:
        for _ in replay(group, task, 2000 + seed, "open", worker, explore=explore):
            pass
    return rows
