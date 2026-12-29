"""Causal UTC replay with per-zone running ledgers for queries and wait minutes."""
from dataclasses import dataclass

from ..concurrent.env import BUCKETS, LAST, SETTLEMENT, Window, refill
from ..stream.env import DEADLINE
from ..world.dynamics import grants, state
from ..world.limits import LIMITS


@dataclass
class Ledger:
    task: str
    seen: int = 0
    calls: int = 0
    minutes: int = 0

    def available(self):
        # Both limits are enforced at every auction, using arrivals through now.
        calls = self.seen * 8 // 25 - self.calls
        waits = (int(LIMITS[self.task][1]) * self.seen - self.minutes) // 10
        return calls, waits

    def debit(self, calls, waits):
        q, w = self.available()
        if not (0 <= calls <= q and 0 <= waits <= w):
            raise ValueError("Exceeded a live budget")
        self.calls += calls
        self.minutes += 10 * waits


def allocate_waits(choices, limit):
    """Admit the largest estimated savings from one more ten-minute observation."""
    waiting = [i for i, c in enumerate(choices) if c.fallback == "W"]
    if len(waiting) <= limit:
        return set(waiting)
    return set(sorted(waiting, key=lambda i: -choices[i].wait_gain)[:limit])


def replay(group, task, tape, profile, act, future, *, metered=True):
    bucket = BUCKETS[profile]
    if not bucket:
        raise ValueError("Use the supervised guard for open replay")
    ledger = Ledger(task)
    left = bucket[0]
    pending = [[] for _ in range(145)]
    active = []
    for now in range(7, 145):
        for w in pending[now]:
            yield w.settle(task, now)
        if now > LAST:
            continue
        left = refill(bucket, now, left)
        start = ledger.seen
        while ledger.seen < len(group) and group[ledger.seen].arrival == now:
            active.append(Window(group[ledger.seen]))
            ledger.seen += 1
        if not active:
            continue
        z = state(len(active), ledger.seen - start)
        available, wait_limit = ledger.available() if metered else (left, len(active))
        choices, bids = [], []
        for i, w in enumerate(active):
            w.reveal(now, len(active))
            c = act(w.signals, w.paid)
            choices.append(c)
            if c.value is not None:
                bids.append((c.value, i))
        bids.sort(key=lambda b: -b[0])
        values = tuple(x for x, _ in bids)
        # Continuation tracks the physical bucket. The live ledger clips the
        # feasible prefixes without pretending to know future arrivals.
        cost = None if future is None else future[now, z, min(2, len(values)), left]
        spend = grants(values, min(left, available), cost)
        left -= spend
        for _, i in bids[:spend]:
            w = active[i]
            w.query(tape)
            choices[i] = act(w.signals, w.paid)
            if choices[i].value is not None:
                raise ValueError("Repeated query at the same tick")
        for _, i in bids[spend:]:
            active[i].denied += 1
        waiting = allocate_waits(choices, wait_limit)
        if metered:
            ledger.debit(spend, len(waiting))
        next_active = []
        for i, (w, c) in enumerate(zip(active, choices)):
            action = "W" if i in waiting else c.stop
            w.path += action
            if action == "W" and len(w.signals) <= DEADLINE:
                next_active.append(w)
            elif action in ("A", "C"):
                pending[w.record.arrival + SETTLEMENT].append(w)
            else:
                raise ValueError("Invalid action or deadline")
        active = next_active
    if active or ledger.seen != len(group):
        raise ValueError("Incomplete queue")
