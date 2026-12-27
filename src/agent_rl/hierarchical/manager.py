"""Semi-Markov control of when to split, which task to run and how much to spend."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from random import Random

from ..hybrid.horizon import HorizonState, WIDTH
from ..hybrid.routing import UNIT

TARGETS = ("anomaly", "voyage")
CAPS = (2, 4, 6)


@dataclass(frozen=True)
class Option:
    target: str
    cap: int


def options(state):
    """Delegation to the flat worker or a bounded block of subtask queries."""
    if state.goal != "joint":
        raise ValueError("The manager requires a joint investigation")
    calls = state.calls
    if not calls:
        return ()
    menu = [Option("joint", state.remaining)]
    for block, target in enumerate(TARGETS):
        if any(i // WIDTH == block for i in calls):
            menu.extend(Option(target, cap) for cap in sorted({min(state.remaining, x) for x in CAPS}))
    return tuple(menu)


def execute(state, advance, workers, action):
    """The simulator owns advance. Workers see only the current public state.

    A local proof or exhausted allowance returns control early. Only the
    actual price of executed actions is deducted from the joint budget.
    """
    if not isinstance(action, Option) or type(action.cap) is not int or action not in options(state):
        raise ValueError("Invalid allocation")
    allowance = action.cap
    steps = []
    while state.calls and allowance:
        if action.target == "joint":
            local, start = state, 0
        else:
            start = TARGETS.index(action.target) * WIDTH
            section = slice(start, start + WIDTH)
            local = HorizonState(action.target, "repeat", state.sizes[section], allowance, state.cells[section])
        if not local.calls:
            break
        choice = workers[action.target](local)
        if type(choice) is not int or choice not in local.calls or choice + start not in state.calls:
            raise ValueError("Worker exceeded its scope")
        index = choice + start
        after = advance(state, index)
        spent = state.remaining - after.remaining
        if not 0 < spent <= allowance or spent != state.cells[index].price:
            raise ValueError("Incorrect tool charge")
        steps.append(index)
        allowance -= spent
        state = after
    if not steps:
        raise ValueError("Empty option")
    return state, tuple(steps)


def _profile(cells):
    hits = sum(c.hit is True for c in cells)
    misses = sum(c.hit is False for c in cells)
    # Done, unknown, one hit, or no hit yet. No oracle or vessel identifier.
    phase = 0 if hits >= 2 or misses >= 5 else 1 if not hits + misses else 2 if hits else 3
    progress = hits, misses, sum(c.stage == "join" for c in cells), sum(c.stage == "backup" for c in cells)
    return phase, progress


@lru_cache(maxsize=8192)
def _features(state):
    a, b = _profile(state.cells[:WIDTH]), _profile(state.cells[WIDTH:])
    count_bin = sum(state.sizes) // 2000
    return tuple((action, (action, a[0], b[0]), (action, a[1], b[1]),
                  (action, a[1], b[1], count_bin)) for action in options(state))


def _predict(table, keys):
    estimate = 0.0
    for depth, key in enumerate(keys):
        if key in table:
            total, n = table[key]
            weight = 5 if depth else 0
            estimate = (total + weight * estimate) / (n + weight)
    return estimate


def _samples(audit, budget, workers, rng, paths):
    """Branch only on manager-training vessels. Reuse observed states across paths."""
    seen = set()
    for _ in range(paths):
        state = audit.start(budget)
        while state.calls:
            features = _features(state)
            selected = rng.choice(features)
            if state in seen:
                state, _ = execute(state, audit.step, workers, selected[0])
                continue
            seen.add(state)
            for keys in features:
                after, _ = execute(state, audit.step, workers, keys[0])
                immediate = -UNIT * (state.remaining - after.remaining)
                if after.proof is not None:
                    immediate += 1.0
                # Only the supervised label uses privileged continuation costs.
                minimum = audit.minimum(after)
                teacher = (immediate if after.proof is not None else
                           immediate + 1.0 - UNIT * minimum if minimum <= after.remaining else 0.0)
                yield state.remaining, keys, immediate, after.remaining, _features(after), teacher
                if keys == selected:
                    successor = after
            state = successor


def fit(audits, budget, workers, seed, paths=4):
    """Fit an undiscounted option Q function and a matched supervised manager.

    Every option spends a positive number of credits, allowing backward
    fitted Q iteration over the finite budget. No test-time rollouts.
    """
    if not audits or paths < 1 or budget < 1:
        raise ValueError("Training needs cases, paths and a positive budget")
    rng = Random(seed)
    rows = defaultdict(list)
    for audit in audits:
        for remaining, *sample in _samples(audit, budget, workers, rng, paths):
            rows[remaining].append(sample)
    q, sl = {}, {}
    for left in range(1, budget + 1):
        q[left], sl[left] = {}, {}
        for keys, immediate, remaining, future, teacher in rows[left]:
            bootstrap = max((_predict(q[remaining], x) for x in future), default=0.0)
            for table, label in ((q[left], immediate + bootstrap), (sl[left], teacher)):
                for key in keys:
                    total, n = table.get(key, (0.0, 0))
                    table[key] = total + label, n + 1
    return Manager(q), Manager(sl)


@dataclass
class Manager:
    values: dict

    def choose(self, state, restriction=None):
        candidates = _features(state)
        if not candidates:
            raise ValueError("No legal option")
        if restriction == "order_only":
            candidates = [x for x in candidates if x[0].target != "joint" and x[0].cap == min(6, state.remaining)]
        elif restriction == "budget_only":
            target = TARGETS[state.calls[0] // WIDTH]
            candidates = [x for x in candidates if x[0].target == target]
        elif restriction is not None:
            raise ValueError("Unknown ablation")
        table = self.values[state.remaining]
        return max(candidates, key=lambda x: round(_predict(table, x), 10))[0]


def play(audit, budget, workers, manager, restriction=None):
    state = audit.start(budget)
    route = []
    while state.calls:
        action = manager.choose(state, restriction)
        state, steps = execute(state, audit.step, workers, action)
        route.append((action.target, action.cap, steps))
    return state, route
