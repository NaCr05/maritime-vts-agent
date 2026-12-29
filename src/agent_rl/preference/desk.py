"""One desk per UTC day. Decisions see only a redacted immutable slate."""
from dataclasses import dataclass

from ..concurrent.env import LAST, SETTLEMENT, Window
from ..credit.queue import clone
from ..stream.env import DEADLINE
from ..world.limits import LIMITS

# Maximum balance and grant interval in slots with fresh arrivals.
PROFILES = {"tight": (4, 4), "medium": (6, 2)}
WIDTH = 3
DEFER = -1
START = 7
END = 144


@dataclass(frozen=True)
class Offer:
    signals: tuple
    paid: tuple
    value: float
    raw: float
    wait: bool
    alert: bool
    wait_gain: float


@dataclass(frozen=True)
class Slate:
    now: int
    issued: int
    required: int
    balance: int
    until_refill: int
    arrivals: int
    active: int
    wait_limit: int
    offers: tuple
    actions: tuple
    history: tuple


def waiters(choices, limit):
    waiting = [i for i, c in enumerate(choices) if c.fallback == "W"]
    if len(waiting) > limit:
        waiting.sort(key=lambda i: -choices[i].wait_gain)
    return set(waiting[:limit])


class Desk:
    def __init__(self, records, profile, task, tape, worker):
        self.task, self.tape, self.worker = task, tape, worker
        self.batches = [[] for _ in range(END + 1)]
        if not records or len({r.case_id for r in records}) != len(records):
            raise ValueError("Empty or duplicate roster")
        for r in sorted(records, key=lambda r: r.case_id):
            if not START <= r.arrival <= END - SETTLEMENT:
                raise ValueError("Invalid UTC arrival")
            self.batches[r.arrival].append(r)
        self.balance = self.quota = 0
        self.cap, self.period = PROFILES[profile]
        self.now = START - 1
        self.active, self.history = [], ()
        self.used = self.seen = self.waits = self.calls = 0
        self.ready = False

    def fork(self):
        if not self.ready:
            raise ValueError("Fork requires a decision state")
        q = object.__new__(Desk)
        q.__dict__.update(vars(self))
        q.active = [clone(w) for w in self.active]
        # Choices and arrival batches are replaced or read, never mutated.
        return q

    def advance(self):
        if self.ready or self.now >= LAST:
            raise ValueError("Unexpected clock transition")
        self.now += 1
        batch = self.batches[self.now]
        if batch and self.used % self.period == 0:
            self.quota += 1
            self.balance += 1
        self.active.extend(Window(r) for r in batch)
        self.seen += len(batch)
        self.wait_limit = (int(LIMITS[self.task][1]) * self.seen - 10 * self.waits) // 10
        if not 0 <= self.balance <= self.cap or self.wait_limit < 0:
            raise ValueError("Live resource limit breached")
        self.choices = []
        for w in self.active:
            w.reveal(self.now, len(self.active))
            self.choices.append(self.worker(w.signals, w.paid))
        self.arrivals = len(batch)
        self.order = []
        self.used += int(bool(batch))
        self.until = (-self.used) % self.period + 1
        self.actions, self.required = (DEFER,), 0
        if self.balance:
            self.order = [i for i, c in enumerate(self.choices) if c.raw is not None]
            self.order.sort(key=lambda i: (self.choices[i].value or 0, self.choices[i].raw),
                            reverse=True)
            if len(self.order) < self.balance:
                raise ValueError("Unbacked query credits")
            # No future arrival schedule. If no one buys, at least B eligible
            # waiters must survive to back B credits. Changing one worker's
            # choice can displace at most one such waiter. Otherwise redeem
            # the entire balance now, on distinct active requests.
            available = waiters(self.choices, self.wait_limit)
            backed = sum(len(self.active[i].paid) < 2 for i in available)
            if backed < self.balance:
                self.required = self.balance
            elif self.balance == self.cap and self.until == 1:
                self.required = 1
            pool = tuple(range(min(len(self.order) - self.fixed, WIDTH)))
            self.actions = pool if self.required else (DEFER, *pool)
        self.ready = True

    @property
    def fixed(self):
        # In a mandatory batch the first B-1 ranks are common to all actions.
        return max(0, self.required - 1)

    def observe(self):
        if not self.ready:
            raise ValueError("No active decision")
        offers = []
        for i in self.order[self.fixed:self.fixed + WIDTH]:
            c, w = self.choices[i], self.active[i]
            offers.append(Offer(w.signals, w.paid, c.value or 0., c.raw / 1000,
                                c.fallback == "W", c.stop == "A", c.wait_gain / 1000))
        return Slate(self.now, self.quota, self.required, self.balance, self.until,
                     self.arrivals, len(self.active), self.wait_limit,
                     tuple(offers), self.actions, self.history)

    def step(self, action):
        if not self.ready or action not in self.actions:
            raise ValueError("Illegal grant or deferral")
        self.ready = False
        choices = self.choices.copy()
        bought = 0 if action == DEFER else max(1, self.required)
        grants = self.order[:self.fixed]
        if bought:
            grants.append(self.order[self.fixed + action])
        for i in grants:
            w = self.active[i]
            w.query(self.tape)
            choices[i] = self.worker(w.signals, w.paid)
            self.balance -= 1
            self.calls += 1
        self.history = (*self.history[-11:], (self.arrivals, len(self.active), bought))
        allowed = waiters(choices, self.wait_limit)
        self.waits += len(allowed)
        keep, done = [], []
        for i, w in enumerate(self.active):
            if i in allowed:
                if len(w.signals) > DEADLINE:
                    raise ValueError("Expired wait")
                w.path += "W"
                keep.append(w)
            else:
                w.path += choices[i].stop
                done.append(w)
        self.active = keep
        return done

    def check(self):
        if (self.ready or self.now != LAST or self.active or self.calls != self.quota
                or self.balance or (self.used + self.period - 1) // self.period != self.quota):
            raise ValueError("Unfinished day or unequal expenditure")


def replay(records, profile, task, tape, worker, choose):
    q = Desk(records, profile, task, tape, worker)
    pending = [[] for _ in range(END + 1)]
    rows, trace = [], []
    for now in range(START, END + 1):
        for w in pending[now]:
            rows.append(w.settle(task, now))
        if now <= LAST:
            q.advance()
            a = choose(q.observe()) if len(q.actions) > 1 else q.actions[0]
            trace.append((now, q.balance, q.arrivals, q.required, a))
            for w in q.step(a):
                pending[w.record.arrival + SETTLEMENT].append(w)
    q.check()
    if (len(rows) != len(records) or sum(r["queries"] for r in rows) != q.quota
            or sum(r["tick"] for r in rows) != q.waits):
        raise ValueError("Broken settlement ledger")
    return rows, trace, q.quota
