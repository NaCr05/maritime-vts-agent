"""Eight arriving vessels, one non-renewable query pool, no look-ahead."""
from dataclasses import dataclass
from functools import lru_cache

from ..stream.env import BUDGET, Stream

SIZE = 8
BUDGETS = (2, 4, SIZE * BUDGET)


@dataclass(frozen=True)
class Arrival:
    """Only the free history before the first proposed query reaches the allocator."""
    history: tuple[str, ...]
    left: int
    remaining: int  # vessels including the current one

    @property
    def limit(self):
        return min(self.left, BUDGET) if self.history else 0


@dataclass(frozen=True)
class Result:
    path: str
    target: bool
    alert: bool
    tick: int
    queries: int
    failures: int
    cost: int


class Worker:
    """Deterministic lower policy. Caches are private to one fit and one task."""

    def __init__(self, task, act):
        self.task = task
        self.act = lru_cache(maxsize=16384)(act)
        self.request = lru_cache(maxsize=16384)(self._request)
        self.execute = lru_cache(maxsize=49152)(self._execute)

    def _request(self, case):
        # Until the first call there are no fault draws or paid observations.
        env = Stream(case, self.task, tape=0)
        while True:
            action = self.act(env.state, False)
            if action == "query":
                return env.state.bulletins
            if action != "wait":
                return ()
            env.act(action)

    def _execute(self, case, tape, cap):
        env = Stream(case, self.task, tape)
        path = []
        while env.alert is None:
            blocked = len(env.state.replies) >= cap
            action = self.act(env.state, blocked)
            if blocked and action == "query":
                raise ValueError("Lower policy exceeded its grant")
            path.append(action[0].upper())
            env.act(action)
        while env.outcome is None:
            env.advance()
        replies = env.state.replies
        return Result("".join(path), env.outcome, env.alert, env.state.tick, len(replies),
                      sum(reply == "failed" for _, reply in replies), env.cost)

    def clear(self):
        self.request.cache_clear()
        self.execute.cache_clear()
        self.act.cache_clear()


class Fleet:
    """The next ship is revealed only after the previous one settles."""

    def __init__(self, cases, worker, tape, budget):
        if len(cases) != SIZE or len({c.case_id for c in cases}) != SIZE:
            raise ValueError("A fleet needs eight distinct vessel identifiers")
        if type(budget) is not int or not 0 <= budget <= SIZE * BUDGET:
            raise ValueError("Invalid pool size")
        self._queue, self._worker, self._tape = tuple(cases), worker, tape
        self.left, self.position, self.cost = budget, 0, 0

    def observe(self):
        if self.position == SIZE:
            raise ValueError("Fleet already settled")
        history = self._worker.request(self._queue[self.position])
        return Arrival(history, self.left, SIZE - self.position)

    def step(self, cap):
        state = self.observe()
        if type(cap) is not int or not 0 <= cap <= state.limit:
            raise ValueError("Invalid query grant")
        result = self._worker.execute(self._queue[self.position], self._tape, cap)
        self.left -= result.queries  # failures spend a unit, unused capacity is retained
        self.position += 1
        self.cost += result.cost
        return result
