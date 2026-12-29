"""Observable decisions and paired interventions on a shared UTC queue."""
from dataclasses import dataclass, replace
from functools import lru_cache
import random

from ..concurrent.env import BUCKETS, LAST, SETTLEMENT, Window, refill
from ..deadline import gain, sim
from ..stream.env import DEADLINE

HORIZON = 6
END = LAST + SETTLEMENT


def worker(raw, head_predict):
    @lru_cache(maxsize=16384)
    def act(signals, paid):
        c = raw(signals, paid)
        if c.raw is not None:
            estimate = head_predict(gain.features(signals, paid, c))
            # Common shortlist for every ablation. Include profitable quotes
            # from either of the two previously trained estimators.
            amount = max(estimate.direct, estimate.value())
            return replace(c, value=round(amount / 1000, 8) if amount > 0 else None)
        return c
    return act


@dataclass(frozen=True)
class Observation:
    now: int
    period: int
    tokens: int
    arrivals: int
    active: int
    demand: int
    calls: int
    waits: int
    urgent: int


@dataclass(frozen=True)
class Offer:
    rank: int
    price: float
    tick: int
    wait: bool
    stop_alert: bool
    previous: int
    raw: float


@dataclass(frozen=True)
class Trial:
    observation: Observation
    offer: Offer
    denied: tuple
    granted: tuple
    own: float
    peers: float
    later: float


def clone(w):
    # Records, revealed tuples, paths and replies are all immutable.
    other = Window(w.record)
    other.__dict__.update(vars(w))
    return other


class Queue:
    def __init__(self, group, task, tape, profile, act):
        self.group, self.task, self.tape, self.act = group, task, tape, act
        self.bucket = BUCKETS[profile]
        if self.bucket is None:
            raise ValueError("Open replay uses supervision")
        self.left = self.bucket[0]
        self.ledger = sim.Ledger(task)
        self.active = []

    def fork(self):
        other = object.__new__(Queue)
        other.__dict__.update(vars(self))
        other.active = [clone(w) for w in self.active]
        other.ledger = replace(self.ledger)
        return other

    def arrive(self, now):
        self.left = refill(self.bucket, now, self.left)
        start = self.ledger.seen
        while self.ledger.seen < len(self.group) and self.group[self.ledger.seen].arrival == now:
            self.active.append(Window(self.group[self.ledger.seen]))
            self.ledger.seen += 1
        return self.ledger.seen - start

    def propose(self, now, arrivals):
        calls, waits = self.ledger.available()
        self.choices, self.order = [], []
        urgent = 0
        for i, w in enumerate(self.active):
            w.reveal(now, len(self.active))
            urgent += len(w.signals) >= DEADLINE
            c = self.act(w.signals, w.paid)
            self.choices.append(c)
            if c.value is not None:
                self.order.append(i)
        self.order.sort(key=lambda i: -self.choices[i].value)
        self.obs = Observation(now, self.bucket[1], self.left, arrivals, len(self.active),
                               len(self.order), calls, waits, urgent)
        self.limit = min(calls, self.left, len(self.order))

    def offers(self):
        for rank, i in enumerate(self.order[:self.limit]):
            w, c = self.active[i], self.choices[i]
            yield Offer(rank, c.value, len(w.signals) - 1, c.fallback == "W",
                        c.stop == "A", len(w.paid), c.raw / 1000)

    def step(self, n):
        if not 0 <= n <= self.limit:
            raise ValueError("Infeasible query allocation")
        self.left -= n
        choices = self.choices.copy()
        for i in self.order[:n]:
            w = self.active[i]
            w.query(self.tape)
            choices[i] = self.act(w.signals, w.paid)
            if choices[i].value is not None:
                raise ValueError("Repeated offer")
        for i in self.order[n:]:
            self.active[i].denied += 1
        waiting = sim.allocate_waits(choices, self.obs.waits)
        self.ledger.debit(n, len(waiting))
        done, keep = [], []
        for i, w in enumerate(self.active):
            action = "W" if i in waiting else choices[i].stop
            w.path += action
            if action == "W" and len(w.signals) <= DEADLINE:
                keep.append(w)
            elif action in ("A", "C"):
                done.append(w)
            else:
                raise ValueError("Invalid stop or expired window")
        self.active = keep
        return done


def replay(group, task, tape, profile, act, decide):
    q = Queue(group, task, tape, profile, act)
    pending = [[] for _ in range(END + 1)]
    for now in range(7, END + 1):
        for w in pending[now]:
            yield w.settle(task, now)
        if now > LAST:
            continue
        arrivals = q.arrive(now)
        if q.active:
            q.propose(now, arrivals)
            n = decide(q.obs, tuple(q.offers())) if q.limit else 0
            for w in q.step(n):
                pending[w.record.arrival + SETTLEMENT].append(w)
    if q.active or q.ledger.seen != len(group):
        raise ValueError("Incomplete queue")


def _state(q):
    # Pre-decision balances at subsequent ticks, including admitted arrivals.
    calls, waits = q.ledger.available()
    n = len(q.active)
    urgent = sum(len(w.signals) >= DEADLINE - 1 for w in q.active)
    return (q.left, n, calls, waits, urgent, max(0, n - waits), min(calls, q.left))


def _branch(snapshot, focal, count):
    q = snapshot.fork()
    start = q.obs.now
    done, states = q.step(count), []
    for now in range(start + 1, start + HORIZON + DEADLINE + 1):
        if now > LAST:
            break
        arrivals = q.arrive(now) if now <= start + HORIZON else 0
        if now <= start + HORIZON:
            states.append(_state(q))
        else:
            q.left = refill(q.bucket, now, q.left)
        if q.active:
            q.propose(now, arrivals)
            done.extend(q.step(q.limit))
    if q.active:
        raise ValueError("Unresolved training cohort")
    states.extend([(0,) * 7] * (HORIZON - len(states)))
    sums = [0., 0., 0.]
    for w in done:
        r = w.record
        row = w.settle(q.task, r.arrival + SETTLEMENT)
        part = 0 if r.case_id == focal else 1 if r.arrival <= start else 2
        # Put extra weight on missed positives in training only.
        miss = row["target"] and not row["alert"]
        sums[part] += row["loss"] + (2 if q.task == "slow" else 4) * miss
    return tuple(states), sums


def intervene(q, offer):
    """Hold higher bids fixed. Both forks pay for failures and keep trading."""
    focal = q.active[q.order[offer.rank]].record.case_id
    denied, a = _branch(q, focal, offer.rank)
    granted, b = _branch(q, focal, offer.rank + 1)
    return Trial(q.obs, offer, denied, granted, *(round(x - y, 8) for x, y in zip(a, b)))


def trials(groups, task, tape, profile, act, seed, rate):
    """Explore legal grant prefixes on development data, preserving live constraints."""
    rng = random.Random(seed)
    for group in groups:
        q = Queue(group, task, tape, profile, act)
        for now in range(7, LAST + 1):
            arrivals = q.arrive(now)
            if not q.active:
                continue
            q.propose(now, arrivals)
            if q.limit and rng.random() < rate:
                yield intervene(q, rng.choice(tuple(q.offers())))
            n = rng.randrange(q.limit + 1) if q.limit and rng.random() < .4 else q.limit
            q.step(n)
