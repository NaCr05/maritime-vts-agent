"""Retrospective AIS audits with dependent tool calls and paid recovery.

An action chooses a section. Its public stage determines which tool runs.
Only HorizonState is an observation. Audit holds the simulator's private
paths, including row matches and the outcome of each possible join.
"""
from dataclasses import dataclass
from random import Random

from ..multitool.env import Case, PARTS


@dataclass(frozen=True, slots=True)
class Cell:
    stage: str
    price: int
    left: int | None = None
    right: int | None = None
    hit: bool | None = None


WIDTH = 2 * PARTS


def _bounds(cells):
    hits = sum(c.hit is True for c in cells)
    return hits, hits + sum(c.hit is None for c in cells)


def _repeat(cells):
    low, high = _bounds(cells)
    return "yes" if low >= 2 else "no" if high < 2 else None


def _verdict(goal, cells):
    if goal == "joint":
        a, b = _repeat(cells[:WIDTH]), _repeat(cells[WIDTH:])
        return f"{a}/{b}" if a and b else None
    if goal == "count":
        low, high = _bounds(cells)
        return str(low) if low == high else None
    return _repeat(cells)


@dataclass(frozen=True, slots=True)
class HorizonState:
    kind: str
    goal: str
    sizes: tuple[int, ...]
    remaining: int
    cells: tuple[Cell, ...]

    @property
    def bounds(self) -> tuple[int, int]:
        """Number of sections containing at least one row matching both tests."""
        return _bounds(self.cells)

    @property
    def proof(self) -> str | None:
        return _verdict(self.goal, self.cells)

    @property
    def calls(self) -> tuple[int, ...]:
        if self.goal == "joint":
            return tuple(i for start in (0, WIDTH)
                         if _repeat(self.cells[start:start + WIDTH]) is None
                         for i in range(start, start + WIDTH)
                         if 0 < self.cells[i].price <= self.remaining)
        if self.proof is not None:
            return ()
        return tuple(i for i, c in enumerate(self.cells) if 0 < c.price <= self.remaining)


def _path(n, left, right, failed):
    a, b = left.bit_count(), right.bit_count()
    done = Cell("done", 0, a, b, bool(left & right))
    if not n:
        return (done,)
    scan = Cell("scan", 1)
    # Marginal counts alone settle zero overlap and forced overlap.
    if not min(a, b) or a + b > n:
        return scan, done
    join = Cell("join", 2 if min(a, b) >= 5 else 1, a, b)
    if failed:
        return scan, join, Cell("backup", 2, a, b), done
    return scan, join, done


@dataclass(frozen=True, slots=True)
class Audit:
    kind: str
    goal: str
    sizes: tuple[int, ...]
    _paths: tuple[tuple[Cell, ...], ...]

    def start(self, budget: int) -> HorizonState:
        if type(budget) is not int or budget < 0:
            raise ValueError("Expected a non-negative integer budget")
        return HorizonState(self.kind, self.goal, self.sizes, budget, tuple(p[0] for p in self._paths))

    def _check(self, state):
        if (state.kind != self.kind or state.goal != self.goal or state.sizes != self.sizes
                or len(state.cells) != len(self._paths)
                or any(c not in p for c, p in zip(state.cells, self._paths))):
            raise ValueError("Evidence is incompatible with this audit")

    def step(self, state: HorizonState, index: int) -> HorizonState:
        self._check(state)
        if type(index) is not int or index not in state.calls:
            raise ValueError("Expected an affordable, unresolved section before proof")
        current = state.cells[index]
        path = self._paths[index]
        successor = path[path.index(current) + 1]
        cells = state.cells[:index] + (successor,) + state.cells[index + 1:]
        return HorizonState(self.kind, self.goal, self.sizes, state.remaining - current.price, cells)

    @property
    def truth(self) -> str:
        return _verdict(self.goal, tuple(p[-1] for p in self._paths))

    def _minimum(self, state, *, calls):
        """Independent sections make the cheapest sufficient subset exact."""
        return sum(self._block_cost(state, offset, calls) for offset in range(0, len(self._paths), WIDTH))

    def _block_cost(self, state, offset, calls):
        cells = state.cells[offset:offset + WIDTH]
        paths = self._paths[offset:offset + WIDTH]
        low, high = _bounds(cells)
        if self.goal == "count":
            target, need = None, high - low
        elif sum(p[-1].hit is True for p in paths) >= 2:
            target, need = True, 2 - low
        else:
            # At most one section can remain potentially positive.
            target, need = False, high - 1
        if need <= 0:
            return 0
        costs = []
        for cell, path in zip(cells, paths):
            if cell.hit is not None or (target is not None and path[-1].hit != target):
                continue
            pending = path[path.index(cell):-1]
            costs.append(len(pending) if calls else sum(c.price for c in pending))
        return sum(sorted(costs)[:need])

    def minimum(self, state: HorizonState) -> int:
        """Oracle additional credits to proof, ignoring the available budget."""
        self._check(state)
        return self._minimum(state, calls=False)

    @property
    def min_calls(self) -> int:
        """Fewest calls to proof from reset under an unlimited budget."""
        return self._minimum(self.start(0), calls=True)


def build(case: Case, goal: str, *, seed=17, failure=0.2) -> Audit:
    """Halve each time-ordered third of the two aligned monthly event masks.

    Assign an independent simulated join failure to each zero-based section.
    The tape is shared across goals, budgets and policies for this vessel-month.
    """
    kind = case.question.kind
    if kind not in ("anomaly", "voyage") or goal not in ("repeat", "count"):
        raise ValueError("Expected an anomaly or voyage case and a repeat or count goal")
    if type(seed) is not int or type(failure) not in (int, float) or not 0 <= failure <= 1:
        raise ValueError("Expected an integer seed and a failure probability in [0, 1]")
    sizes, paths = [], []
    for third, n in enumerate(case.question.sizes[:PARTS]):
        left, right = case.events[third], case.events[third + PARTS]
        for length in (n // 2, n - n // 2):
            part = len(paths)
            rng = Random(f"ais-join:{seed}:{case.vessels[0]}:{case.month}:{kind}:{part}")
            mask = (1 << length) - 1
            paths.append(_path(length, left & mask, right & mask, rng.random() < failure))
            sizes.append(length)
            left >>= length
            right >>= length
    return Audit(kind, goal, tuple(sizes), tuple(paths))


def joint(anomaly_case: Case, voyage_case: Case, *, seed=17, failure=0.2) -> Audit:
    """Resolve two repeat questions with a shared budget, anomaly first in the verdict."""
    if (anomaly_case.question.kind != "anomaly" or voyage_case.question.kind != "voyage"
            or anomaly_case.vessels != voyage_case.vessels or anomaly_case.month != voyage_case.month
            or anomaly_case.question.sizes != voyage_case.question.sizes):
        raise ValueError("Expected aligned anomaly and voyage cases for the same vessel-month")
    anomaly = build(anomaly_case, "repeat", seed=seed, failure=failure)
    voyage = build(voyage_case, "repeat", seed=seed, failure=failure)
    return Audit("joint", "joint", anomaly.sizes + voyage.sizes, anomaly._paths + voyage._paths)
