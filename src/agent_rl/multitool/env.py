"""Typed tool calls, partial observations and certificates for four AIS questions."""
from dataclasses import dataclass, replace
from functools import lru_cache
from math import isfinite

# Left and right are two predicates on the same rows, except for the two ships
# in a comparison. Positions 0..2 are the left thirds, 3..5 the right thirds.
SOURCES = {
    "anomaly": ("speed_alerts", "speed_at_least_10"),
    "voyage": ("sampling_gaps", "voyage_legs"),
    "compare": ("low_speed_points", "low_speed_points"),
    "conflict": ("low_speed_points", "voyage_samples"),
}
PARTS = 3


@dataclass(frozen=True)
class Call:
    """Public action. A part of 0 requests the entire monthly scope."""
    tool: str
    subject: str = "A"
    part: int = 0
    source: str = ""

    def __post_init__(self):
        if type(self.part) is not int or not 0 <= self.part <= PARTS:
            raise ValueError("Use 0 for all samples or a part from 1 through 3")


@lru_cache(maxsize=4)
def catalog(kind):
    left, right = SOURCES[kind]
    calls = []
    for part in (1, 2, 3, 0):
        calls.extend([Call(left, "A", part), Call(right, "B" if kind == "compare" else "A", part)])
    if kind == "compare":
        calls.append(Call("compare_speed_ranges", "AB"))
    else:
        calls.extend(Call("event_counts", source=name) for name in (left, right))
    return tuple(calls)


@dataclass(frozen=True)
class Prices:
    batch: int = 2
    index: int = 1
    unit: float = 0.02

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in (self.batch, self.index)):
            raise ValueError("Prices must be positive integer credits")
        if not isfinite(self.unit) or self.unit < 0:
            raise ValueError("Price per credit must be finite and non-negative")

    def charge(self, call):
        if call.tool in ("event_counts", "compare_speed_ranges"):
            return self.index
        return 1 if call.part else self.batch


@dataclass(frozen=True)
class Question:
    kind: str
    sizes: tuple[int, ...]
    claims: tuple[int, ...] = ()

    def __post_init__(self):
        if self.kind not in SOURCES or len(self.sizes) != 6 or any(type(n) is not int or n < 1 for n in self.sizes):
            raise ValueError("Need two sets of three nonempty partitions")
        if self.kind != "compare" and self.sizes[:3] != self.sizes[3:]:
            raise ValueError("Intersection queries need matching row partitions")
        if self.kind == "conflict":
            if len(self.claims) != 2 or self.claims[0] == self.claims[1] or any(
                type(x) is not int or not 0 <= x <= sum(self.sizes[:3]) for x in self.claims
            ):
                raise ValueError("Expected two distinct, in-range report counts")
        elif self.claims:
            raise ValueError("Reports are only provided on conflict tasks")

    @property
    def answers(self):
        if self.kind == "conflict":
            return ("first", "second", "neither", "abstain")
        return ("yes", "no", "abstain")


@dataclass(frozen=True)
class Cell:
    """A count interval or exact row membership, encoded as a local bitset."""
    low: int
    high: int
    bits: int | None = None


@dataclass(frozen=True)
class Case:
    """Simulator-only inputs. Never hand this object to a test policy."""
    vessels: tuple[int, ...]
    month: str
    question: Question
    events: tuple[int, ...]

    def __post_init__(self):
        if len(self.vessels) != (2 if self.question.kind == "compare" else 1) or len(set(self.vessels)) != len(self.vessels):
            raise ValueError("Expected distinct vessels in scope")
        if len(self.events) != 6 or any(type(x) is not int or x < 0 or x.bit_length() > n
                                        for x, n in zip(self.events, self.question.sizes)):
            raise ValueError("Event rows must belong to their declared partition")

    def query(self, call: Call):
        """Execute a whitelisted projection of the locally indexed AIS events."""
        kind = self.question.kind
        slot = catalog(kind).index(call)
        if call.tool == "compare_speed_ranges":
            # Relative to 0.5 kn, a range can be entirely low, entirely
            # non-low or mixed. Never return the exact mixed count here.
            for pos, (bits, n) in enumerate(zip(self.events, self.question.sizes)):
                count = bits.bit_count()
                yield pos, Cell(count, count) if count in (0, n) else Cell(1, n - 1)
            return
        start = (slot % 2) * PARTS
        positions = (start + call.part - 1,) if call.part else range(start, start + PARTS)
        for pos in positions:
            bits = self.events[pos]
            count = bits.bit_count()
            yield pos, Cell(count, count, None if call.tool == "event_counts" else bits)


@lru_cache(maxsize=16384)
def legal(kind, mask, remaining, prices):
    """No repeat requests. Batch and incremental reads on one source are alternatives."""
    calls = catalog(kind)
    result = []
    for i, call in enumerate(calls):
        if mask & (1 << i) or prices.charge(call) > remaining:
            continue
        lane = i % 2
        batch = 1 << (6 + lane)
        parts = 0b010101 << lane
        if i < 6 and mask & batch:
            continue
        if 6 <= i < 8 and mask & parts:
            continue
        if call.tool == "event_counts" and (mask & batch or mask & parts == parts):
            continue
        result.append(call)
    return tuple(result)


@dataclass(frozen=True)
class State:
    question: Question
    cells: tuple[Cell, ...]
    remaining: int
    prices: Prices
    mask: int = 0

    @property
    def calls(self):
        return legal(self.question.kind, self.mask, self.remaining, self.prices)

    @property
    def actions(self):
        return self.calls + self.question.answers

    @property
    def bounds(self):
        """Intersection count, or an integer cross-product difference for rates."""
        q = self.question
        left, right = self.cells[:3], self.cells[3:]
        if q.kind == "compare":
            na, nb = sum(q.sizes[:3]), sum(q.sizes[3:])
            low = sum(x.low for x in left) * nb - sum(x.high for x in right) * na
            high = sum(x.high for x in left) * nb - sum(x.low for x in right) * na
            return low, high
        low = high = 0
        for a, b, n in zip(left, right, q.sizes):
            if a.bits is not None and b.bits is not None:
                exact = (a.bits & b.bits).bit_count()
                low += exact
                high += exact
            else:
                low += max(0, a.low + b.low - n)
                high += min(a.high, b.high)
        return low, high

    @property
    def proof(self):
        low, high = self.bounds
        if self.question.kind == "conflict":
            first, second = self.question.claims
            if low == high == first:
                return "first"
            if low == high == second:
                return "second"
            if not (low <= first <= high or low <= second <= high):
                return "neither"
            return None
        return "yes" if low > 0 else "no" if high <= 0 else None


def initial(question, budget, prices):
    if type(budget) is not int or budget < 0 or budget * prices.unit >= 1:
        raise ValueError("Use a non-negative integer budget with total penalty below 1")
    return State(question, tuple(Cell(0, n) for n in question.sizes), budget, prices)


def acquire(case, state, call):
    """The same transition is used online, for replay and in training."""
    if not isinstance(call, Call) or call not in state.calls:
        raise ValueError("Unknown, repeated, incompatible or unaffordable tool call")
    cells = list(state.cells)
    for i, new in case.query(call):
        if cells[i].bits is None:
            cells[i] = new
    slot = catalog(state.question.kind).index(call)
    return replace(state, cells=tuple(cells), remaining=state.remaining - state.prices.charge(call),
                   mask=state.mask | (1 << slot))


@dataclass(frozen=True)
class Step:
    observation: State
    reward: float
    outcome: str | None = None

    @property
    def done(self):
        return self.outcome is not None


class ToolEnv:
    def __init__(self, case, budget, prices=Prices()):
        self._case = case
        self._start = initial(case.question, budget, prices)
        self._done = True

    def reset(self):
        self._state = self._start
        self._done = False
        return self._state

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset() before a new episode")
        state = self._state
        if isinstance(action, Call):
            self._state = acquire(self._case, state, action)
            return Step(self._state, -state.prices.unit * state.prices.charge(action))
        if action not in state.question.answers:
            raise ValueError("Unknown decision")
        self._done = True
        proof = state.proof
        if action == "abstain":
            return Step(state, 0.0, "missed" if proof else "abstained")
        if action == proof:
            return Step(state, 1.0, "certified")
        return Step(state, -1.0, "contradicted" if proof else "unsupported")
