"""Discrete-event AIS replay. Each zone has its own clock and token bucket."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby

from ..stream.env import (DEADLINE, SETTLEMENT, SCENARIOS, bulletin, failure, inspect,
                          target, terminal_cost)
from ..stream.policy import SIGNAL, _detail

PRICES = SCENARIOS["nominal"]
# (capacity, refill period in UTC ten-minute ticks). None is genuinely uncapped.
BUCKETS = {"tight": (1, 6), "medium": (2, 3), "open": None}
LAST = 137 + DEADLINE
POLICIES = ("risk_sl", "priority_sl", "risk_voi", "veto", "local", "residual")


@dataclass(frozen=True)
class Bid:
    """Action without a grant and priority of buying a report. None means abstain."""
    fallback: str
    value: float | None = None


def pressure(active, arrivals):
    """Observable load and a burst flag, computed before any allocation."""
    return 2 * min(active, 4) + int(arrivals >= 2)


def refill(bucket, now, left):
    capacity, period = bucket
    return min(capacity, left + int(now % period == 0))


def allocate(bids, left, values=None):
    """Maximize current bids plus estimated future value of the unspent tokens."""
    # Stable sorting preserves arrival order then the anonymized tie-break.
    bids.sort(key=lambda entry: -entry[0])
    cap = min(left, len(bids))
    if values is None:
        return cap
    best, score, immediate = 0, values[left], 0
    for count in range(1, cap + 1):
        immediate += bids[count - 1][0]
        utility = immediate + values[left - count]
        if utility >= score:  # prefer using a token on exact ties
            best, score = count, utility
    return best


class Window:
    """The simulator owns the record. The worker only sees the revealed prefix."""

    def __init__(self, record):
        self.record = record
        self.signals = ()
        self.paid = ()
        self.path = ""
        self.peak = self.denied = self.failures = 0

    def reveal(self, now, size):
        tick = now - self.record.arrival
        if tick != len(self.signals) or tick > DEADLINE:
            raise ValueError("Out-of-order bulletin")
        block = self.record.minutes[10 * tick:10 * tick + 10]
        self.signals += (SIGNAL[bulletin(block)],)
        self.peak = max(self.peak, size)

    def query(self, tape):
        tick = len(self.signals) - 1
        if (tick < 0 or len(self.paid) >= 2 or
                (self.paid and self.paid[-1][0] == tick)):
            raise ValueError("Illegal query")
        failed = failure(self.record.case_id, tick, tape, PRICES)
        self.failures += int(failed)
        reply = 0 if failed else _detail(inspect(self.record.minutes[10 * tick:10 * tick + 10]))
        self.paid += ((tick, reply),)
        self.path += "Q"

    def settle(self, task, now):
        r = self.record
        if now != r.arrival + SETTLEMENT or self.path[-1:] not in ("A", "C"):
            raise ValueError("Early or missing settlement")
        positive = target(r.minutes, task)
        tick, alert, calls = len(self.signals) - 1, self.path[-1] == "A", len(self.paid)
        cost = (PRICES.wait * tick + PRICES.query * calls
                + terminal_cost(PRICES, tick, positive, alert))
        return dict(zone=r.zone, vessel=r.case_id, arrival=r.arrival, target=positive,
                    alert=alert, tick=tick, queries=calls, failures=self.failures,
                    loss=cost / 1000, peak=self.peak, denied=self.denied,
                    first_query=self.paid[0][0] if calls else -1, path=self.path)


def queues(records):
    """Group offline input by service area. Neither dates nor IDs reach the model."""
    if not records or len({r.case_id for r in records}) != len(records):
        raise ValueError("Missing or duplicate vessel")
    ordered = sorted(records, key=lambda r: (r.zone, r.arrival, r.case_id))
    if any(not 7 <= r.arrival <= 137 for r in ordered):
        raise ValueError("Arrival outside the replay day")
    return [tuple(group) for _, group in groupby(ordered, key=lambda r: r.zone)]


def replay(queue, task, tape, profile, policy, decide, future=None, *, observe=None,
           protect=True):
    """Yield completed vessels at minute 80. A wait returns at the next UTC tick.

    All current bulletins arrive before allocation. Even a query that fails uses
    a token and a per-ship attempt. There is no second auction within a tick.
    """
    bucket = BUCKETS[profile]
    if policy not in POLICIES:
        raise ValueError("Unknown policy")
    guarded = protect and policy in ("residual", "local", "veto") and bucket is None
    rule = "risk_sl" if guarded else policy
    reserve = bucket is not None and policy in ("residual", "veto")
    if reserve and future is None:
        raise ValueError("Missing continuation values")
    pending, active = defaultdict(list), []
    left, index = bucket[0] if bucket else 0, 0
    for now in range(7, LAST + 1 + SETTLEMENT - DEADLINE):
        for ship in pending.pop(now, ()):
            yield ship.settle(task, now)
        if bucket:
            left = refill(bucket, now, left)
        before = index
        while index < len(queue) and queue[index].arrival == now:
            active.append(Window(queue[index]))
            index += 1
        if not active and observe is None:
            continue
        load = pressure(len(active), index - before)
        bids, choices = [], []
        for i, ship in enumerate(active):
            ship.reveal(now, len(active))
            bid = decide(rule, ship.signals, ship.paid)
            choices.append(bid.fallback)
            if bid.value is not None:
                bids.append((bid.value, i))
        if observe is not None and now <= LAST:
            observe(now, load, tuple(sorted((v for v, _ in bids), reverse=True)))
        if bids:
            if bucket:
                count = allocate(bids, left, future[now][load] if reserve else None)
                left -= count
            else:
                count = len(bids)
            for _, i in bids[:count]:
                ship = active[i]
                ship.query(tape)
                reply = decide(rule, ship.signals, ship.paid)
                if reply.value is not None:
                    raise ValueError("Repeated query at the same tick")
                choices[i] = reply.fallback
            for _, i in bids[count:]:
                active[i].denied += 1
        waiting = []
        for ship, action in zip(active, choices):
            ship.path += action
            if action == "W" and len(ship.signals) <= DEADLINE:
                waiting.append(ship)
            elif action in ("A", "C"):
                pending[ship.record.arrival + SETTLEMENT].append(ship)
            else:
                raise ValueError("Illegal terminal action or wait")
        active = waiting
    if pending or active or index != len(queue):
        raise ValueError("Incomplete replay or unsorted queue")
