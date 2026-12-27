"""A small partially observed AIS task with an exact, evidence-only reward."""
from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil, isfinite
from typing import Literal

Decision = Literal["yes", "no", "abstain"]
Action = int | Decision  # zero-based window index or a final decision
DECISIONS = ("yes", "no", "abstain")


@dataclass(frozen=True)
class Case:
    """Private simulator input. Keep identity and unobserved counts off the policy path."""
    vessel: int
    month: str
    sizes: tuple[int, ...]
    low: tuple[int, ...]

    def __post_init__(self):
        if (not isinstance(self.sizes, tuple) or not isinstance(self.low, tuple)
                or not self.sizes or len(self.sizes) != len(self.low)):
            raise ValueError("Each window needs a size and a low-speed count")
        if any(type(n) is not int or type(k) is not int or not 0 <= k <= n or n < 1
               for n, k in zip(self.sizes, self.low)):
            raise ValueError("Expected positive window sizes and counts within each window")


@dataclass(frozen=True)
class Observation:
    """The complete policy input, including the evidence from previous queries."""
    sizes: tuple[int, ...]
    low: tuple[int | None, ...]
    queries: tuple[int, ...]
    remaining: int
    required: int
    cost: float

    @property
    def bounds(self) -> tuple[int, int]:
        lower = sum(k for k in self.low if k is not None)
        hidden = sum(n for n, k in zip(self.sizes, self.low) if k is None)
        return lower, lower + hidden

    @property
    def proof(self) -> Decision | None:
        lower, upper = self.bounds
        if lower >= self.required:
            return "yes"
        if upper < self.required:
            return "no"
        return None

    @property
    def actions(self) -> tuple[Action, ...]:
        return self.queries + DECISIONS


@dataclass(frozen=True)
class Step:
    observation: Observation
    reward: float
    outcome: str | None = None

    @property
    def done(self):
        return self.outcome is not None


class WindowEnv:
    """Reveal one window at a time. Exhausting the budget still requires a decision."""

    def __init__(self, case: Case, budget: int, *, threshold=0.5, cost=0.02,
                 initial=(0,), blocked=()):
        self._case = case
        threshold = Fraction(str(threshold))
        windows = range(len(case.sizes))
        if type(budget) is not int or not 0 <= budget <= len(windows):
            raise ValueError("Invalid query budget")
        if not 0 < threshold <= 1 or not isfinite(cost) or cost < 0 or budget * cost >= 1:
            raise ValueError("Require 0 < threshold <= 1 and 0 <= total query cost < 1")
        initial, blocked = tuple(initial), tuple(blocked)
        selected = initial + blocked
        if len(set(selected)) != len(selected) or any(type(i) is not int or i not in windows for i in selected):
            raise ValueError("Initial and blocked indices must be valid and disjoint")
        visible = tuple(k if i in initial else None for i, k in enumerate(case.low))
        queries = tuple(i for i in windows if i not in selected and budget > 0)
        self._start = Observation(case.sizes, visible, queries, budget,
                                  ceil(threshold * sum(case.sizes)), cost)
        self._done = True

    def reset(self) -> Observation:
        self._done = False
        self._state = self._start
        return self._state

    def step(self, action: Action) -> Step:
        if self._done:
            raise RuntimeError("Call reset() before starting a new episode")
        state = self._state
        if type(action) is int and action in state.queries:
            low = list(state.low)
            low[action] = self._case.low[action]
            remaining = state.remaining - 1
            queries = tuple(i for i in state.queries if i != action) if remaining else ()
            self._state = replace(state, low=tuple(low), remaining=remaining, queries=queries)
            return Step(self._state, -state.cost)
        if not isinstance(action, str) or action not in DECISIONS:
            raise ValueError(f"Illegal action {action!r}, allowed {state.actions}")
        self._done = True
        if action == "abstain":
            return Step(state, 0.0, "missed" if state.proof else "abstained")
        if action == state.proof:
            return Step(state, 1.0, "certified")
        return Step(state, -1.0, "contradicted" if state.proof else "unsupported")
