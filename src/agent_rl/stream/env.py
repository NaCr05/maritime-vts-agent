"""Causal replay. Time is measured from the end of the free warm-up block."""
from dataclasses import dataclass, replace
from hashlib import sha256

TASKS = ("slow", "sparse")
DEADLINE = 5
SETTLEMENT = 7
BUDGET = 2


@dataclass(frozen=True)
class Prices:
    # Integer thousandths of a false alarm. Failure probability in percent.
    query: int = 30
    wait: int = 20
    miss: int = 4000
    delay: int = 40
    failure: int = 15


SCENARIOS = {"nominal": Prices(), "outage": Prices(query=90, failure=45),
             "high_risk": Prices(miss=8000, delay=80)}


@dataclass(frozen=True)
class Detail:
    reports: int
    low: int
    last: int | None
    silence: int


@dataclass(frozen=True)
class State:
    bulletins: tuple[str, ...]
    replies: tuple[tuple[int, Detail | str], ...] = ()

    @property
    def tick(self):
        return len(self.bulletins) - 1

    @property
    def detail(self):
        if self.replies and self.replies[-1][0] == self.tick:
            return self.replies[-1][1]
        return None

    @property
    def legal(self):
        actions = ["clear", "alert"]
        if self.tick < DEADLINE:
            actions.append("wait")
        if self.detail is None and len(self.replies) < BUDGET:
            actions.append("query")
        return tuple(actions)


def bulletin(block):
    if block == "." * 10:
        return "silent"
    return "moving" if max(block) >= "3" else "below3"


def inspect(block):
    recent = block.rstrip(".")
    return Detail(10 - block.count("."), block.count("0"),
                  int(recent[-1]) if recent else None, 10 - len(recent))


def failure(case_id, tick, tape, prices):
    key = f"stream-fault-v1/{tape}/{case_id}/{tick}".encode()
    u = int.from_bytes(sha256(key).digest()[:8], "big")
    return u * 100 < prices.failure * (1 << 64)


def target(minutes, task):
    future = minutes[60:80]
    if task == "slow":
        return future.count("0") >= 5
    if task == "sparse":
        return future.count(".") > 15
    raise ValueError(task)


def terminal_cost(prices, tick, positive, alert):
    error = 0 if positive == alert else (prices.miss if positive else 1000)
    return error + (prices.delay * tick if positive else 0)


class Stream:
    """Pass only the immutable observation to a policy. Costs are positive losses.

    An alert/clear locks the decision. Advance the pending clock to tick 7
    to collect the last cost. The policy gets no intervening observations.
    """

    def __init__(self, case, task, tape, prices=SCENARIOS["nominal"]):
        if task not in TASKS:
            raise ValueError(task)
        self._case, self._task, self._tape = case, task, tape
        self._prices = prices
        self.clock = 0
        self.state = State((bulletin(case.minutes[:10]),))
        self.alert = None
        self.outcome = None
        self.cost = 0

    def act(self, action):
        state = self.state
        if self.alert is not None or action not in state.legal:
            raise ValueError("Decision locked or action unavailable")
        fee = 0
        if action == "wait":
            self.clock += 1
            start = self.clock * 10
            signal = bulletin(self._case.minutes[start:start + 10])
            self.state = replace(state, bulletins=state.bulletins + (signal,))
            fee = self._prices.wait
        elif action == "query":
            start = self.clock * 10
            failed = failure(self._case.case_id, self.clock, self._tape, self._prices)
            reply = "failed" if failed else inspect(self._case.minutes[start:start + 10])
            self.state = replace(state, replies=state.replies + ((self.clock, reply),))
            fee = self._prices.query
        else:
            self.alert = action == "alert"
        self.cost += fee
        return fee

    def advance(self):
        if self.alert is None or self.clock >= SETTLEMENT:
            raise ValueError("No decision awaiting settlement")
        self.clock += 1
        if self.clock < SETTLEMENT:
            return 0
        self.outcome = target(self._case.minutes, self._task)
        fee = terminal_cost(self._prices, self.state.tick, self.outcome, self.alert)
        self.cost += fee
        return fee
