"""Residual RL over the risk-constrained supervised worker.

The high-level action is a change to its query ceiling. Fit costs and actual
credit transitions from held-out worker replays, then solve a finite-horizon
empirical MDP. At deployment only the free prefix and resource state are visible.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import ceil

import numpy as np

from ..stream import risk
from ..stream.env import BUDGET, SCENARIOS
from .env import Arrival, SIZE, Worker

POLICIES = ("risk_sl", "risk_voi", "quota", "myopic", "fleet_q", "residual")
PRICES = SCENARIOS["nominal"]
MARGIN = 10  # cost of changing the prior's grant, in thousandths, training only
SMOOTHING = 40
FOLDS = 3


def _supervised_tables(train, task, seed):
    """Only the stop channels of the earlier model enter supervised decisions.

    On training folds the other three channels are unused. Avoid nesting a
    second round of cross-fitting for a query gate that SL never consults.
    """
    order = np.random.default_rng(seed).permutation(len(train))[:len(train) * 9 // 10]
    cases = [train[i] for i in order]
    labels = np.array([risk.target(c.minutes, task) for c in cases], dtype=bool)
    models = {}
    for (tick, paid), codes in risk.histories(cases, seed, PRICES).items():
        terminals = risk._terminals(labels, PRICES, tick)
        targets = np.pad(terminals, ((0, 0), (0, 0), (0, 1)))
        models[tick, paid] = risk.Neighbors(codes, tick + 1 + len(paid),
                                            targets.reshape(len(cases), -1))
    return models


def workers(train, validation, task, seed, *, supervised_only=False):
    """Reuse the previous risk-tuned policies without fitting on the new dates."""
    models = (_supervised_tables(train, task, seed) if supervised_only
              else risk.fit_risk(train, task, seed, PRICES))
    indices, _ = risk.select(models, validation, task, PRICES)
    decide = risk.decide(models, PRICES)

    def worker(column):
        return Worker(task, lambda state, blocked: decide(state, column, blocked))

    return (worker(indices["risk_sl"]), None if supervised_only else worker(indices["risk_voi"]),
            indices)


def experiences(train, validation, task, seed):
    """Sample every grant under matched faults on the worker's held-out fold."""
    order = np.random.default_rng(seed).permutation(len(train))
    for ids in np.array_split(order, FOLDS):
        held = set(ids.tolist())
        fit = [c for i, c in enumerate(train) if i not in held]
        base, _, _ = workers(fit, validation, task, seed, supervised_only=True)
        for i in ids:
            case = train[i]
            prefix = base.request(case)
            # Outcomes from the same ship for all options, including unused
            # credits and paid failures. No test fault tape is used in training.
            results = [base.execute(case, 1000 + seed, cap) for cap in range(BUDGET + 1)]
            yield prefix, [(r.cost, r.queries) for r in results]
        base.clear()


def _prefixes(history):
    if not history:
        return [()]
    # Back off to less specific histories for thinly observed combinations.
    # All keys are built before the first paid reply becomes available.
    return [("ask",), (history[-1],), (history[-1], len(history)),
            (history[-1], len(history), history[-2:])]


def transitions(samples):
    """Estimate E[cost] and P(actual spend | observable prefix, grant)."""
    counts = Counter()
    sums = defaultdict(lambda: np.zeros((BUDGET + 1, BUDGET + 2)))
    visits = Counter()
    for history, outcomes in samples:
        if len(outcomes) != BUDGET + 1:
            raise ValueError("Incomplete grant replay")
        row = np.zeros((BUDGET + 1, BUDGET + 2))
        for cap, (cost, spent) in enumerate(outcomes):
            if not 0 <= spent <= cap or cost < 0:
                raise ValueError("Invalid consumption or loss")
            row[cap, 0] = cost
            row[cap, 1 + spent] = 1
        keys = _prefixes(history)
        visits[keys[-1]] += 1
        for key in keys:
            sums[key] += row
            counts[key] += 1
    if not visits:
        raise ValueError("No fleet training examples")
    models = {}
    for key in sorted(sums, key=lambda k: (len(k), k != ("ask",))):
        if len(key) <= 1 and key != () and key != ("ask",):
            parent = ("ask",)
        elif len(key) >= 2:
            parent = key[:-1]
        else:
            parent = None
        if parent is None:
            models[key] = sums[key] / counts[key]
        else:
            models[key] = (sums[key] + SMOOTHING * models[parent]) / (counts[key] + SMOOTHING)
    return models, visits


@dataclass(frozen=True)
class Plan:
    decisions: dict

    def grant(self, state):
        if not state.limit:
            return 0
        for key in reversed(_prefixes(state.history)):
            slot = state.remaining, state.left, key
            if slot in self.decisions:
                return self.decisions[slot]
        return state.limit


def fit_plan(models, visits, *, residual=True, future=True):
    """Back up all possible *actual* spends, never the ceiling itself.

    For residual policies the reference action is the supervised grant.
    Subtract its Q value and learn a correction only for a sufficient saving.
    The learned future cost depends on the ships remaining and the pool.
    """
    choices = {}
    values = np.zeros((SIZE + 1, BUDGET * SIZE + 1))
    mass = sum(visits.values())
    for n in range(1, SIZE + 1):
        for b in range(BUDGET * SIZE + 1):
            continuation = np.zeros(BUDGET + 1)
            if future:
                for spent in range(min(b, BUDGET) + 1):
                    continuation[spent] = values[n - 1, b - spent]
            for key, model in models.items():
                limit = min(b, BUDGET) if key else 0
                q = model[:limit + 1, 0] + model[:limit + 1, 1:] @ continuation
                delta = q - q[limit]
                if residual:
                    delta[:limit] += MARGIN
                # Larger grants break exact ties in favor of the prior.
                action = limit - int(np.argmin(np.round(delta[::-1], 9)))
                choices[n, b, key] = action
                # The margin is a local decision threshold, not an operating
                # cost. Charging it to future ships would reward exhausting
                # the pool merely to avoid subsequent override penalties.
                values[n, b] += visits[key] / mass * q[action]
    return Plan(choices)


def train_plans(samples):
    models, visits = transitions(samples)
    return {"myopic": fit_plan(models, visits, future=False),
            "fleet_q": fit_plan(models, visits, residual=False),
            "residual": fit_plan(models, visits)}


def allocator(policy, budget, plans):
    """Greedy baselines and a paced quota use the same pool and lower policies."""
    @lru_cache(maxsize=16384)
    def allocate(state: Arrival):
        if policy in ("risk_sl", "risk_voi"):
            return state.limit
        # Protect the original single-ship decision only when the *initial*
        # pool covers everyone. Unspent calls need never be used at the end.
        if policy in ("residual", "myopic") and budget >= SIZE * BUDGET:
            return state.limit
        if policy == "quota":
            allowed = ceil((SIZE - state.remaining + 1) * budget / SIZE)
            return min(state.limit, max(0, allowed - (budget - state.left)))
        return plans[policy].grant(state)

    return allocate
