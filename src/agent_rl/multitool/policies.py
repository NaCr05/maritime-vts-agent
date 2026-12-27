"""Policy training on the finite graph of legal tool histories.

An action set uniquely determines the evidence. Different orders can still
cost different amounts in expectation because a certificate stops the plan.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import log1p
from random import Random

import numpy as np

from .env import Prices, ToolEnv, acquire, catalog, initial, legal


def guarded(selector):
    """The same terminal verifier handles every learned query strategy."""
    def policy(state):
        return state.proof or (selector(state) if state.calls else "abstain")
    return policy


def features(state):
    """Use only the public evidence, with a separate model for each task and mask."""
    sizes = state.question.sizes
    n, m = sum(sizes[:3]), sum(sizes[3:])
    x = [log1p(n) / 8, log1p(m) / 8]
    for cell, size in zip(state.cells, sizes):
        x.extend((cell.low / size, cell.high / size, log1p(cell.low) / log1p(size)))
    low, high = state.bounds
    scale = n * m if state.question.kind == "compare" else n
    x.extend((low / scale, high / scale))
    x.extend(claim / n for claim in state.question.claims)
    return x


@lru_cache(maxsize=64)
def graph(kind, budget, prices):
    """Topological order and (call, child mask, immediate reward) edges."""
    if type(budget) is not int or not 0 <= budget <= 4:
        raise ValueError("The enumerated benchmark supports budgets 0 through 4")
    pending = {0: budget}
    nodes = {}
    calls = catalog(kind)
    while pending:
        mask, left = pending.popitem()
        edges = []
        for call in legal(kind, mask, left, prices):
            child = mask | (1 << calls.index(call))
            cost = prices.charge(call)
            edges.append((call, child, -prices.unit * cost))
            if child not in nodes:
                pending[child] = left - cost
        nodes[mask] = edges
    return dict(sorted(nodes.items(), key=lambda item: item[0].bit_count()))


def _training_states(train, budget, prices, nodes):
    states = {0: [initial(x.question, budget, prices) for x in train]}
    for mask, edges in nodes.items():
        for action, child, _ in edges:
            if child not in states:
                states[child] = [acquire(x, state, action) for x, state in zip(train, states[mask])]
    return states


def _neighbors(x, queries, k, groups=None):
    d = ((queries[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
    if groups is not None:
        # A training transition cannot use its own vessel group as evidence
        # for the value of a future decision.
        d[groups[:, None] == groups[None, :]] = np.inf
    j = min(k, len(x)) - 1
    cutoff = np.partition(d, j, axis=1)[:, j, None]
    near = (d <= cutoff + 1e-13) & np.isfinite(d)
    return near / np.maximum(1, near.sum(axis=1, keepdims=True))


@dataclass
class Model:
    actions: tuple
    x: np.ndarray
    supervised: np.ndarray
    fitted: np.ndarray
    plans: list
    returns: np.ndarray


def _best(scores):
    """Break numerical ties in catalog order. Abstention is worth exactly zero."""
    idx = int(np.argmax(np.round(scores, 12)))
    return idx if scores[idx] > 1e-12 else None


class Planners:
    """Same neighborhood, observations, prices and training data for three objectives."""

    def __init__(self, train, budget, groups, *, prices=Prices(), k=10):
        if not train or type(k) is not int or k < 1:
            raise ValueError("Need training cases and k >= 1")
        kind = train[0].question.kind
        if any(x.question.kind != kind for x in train):
            raise ValueError("Train a separate planner for each task")
        nodes = graph(kind, budget, prices)
        states = _training_states(train, budget, prices, nodes)
        group_ids = np.array([groups[x.vessels[0]] for x in train])
        self.k, self.models = k, {}
        self.budget = budget
        self.fixed = ()
        fitted, optimal, schedules = {}, {}, {}
        for mask, edges in reversed(nodes.items()):
            solved = np.array([s.proof is not None for s in states[mask]])
            fitted[mask] = solved.astype(float)
            optimal[mask] = solved.astype(float)
            plans = []
            values = []
            # Open-loop continuation sequences. Each plan may terminate as
            # soon as proof is obtained, or voluntarily end before the cap.
            for action, child, reward in edges:
                for suffix, payoff in schedules[child]:
                    plans.append((action, *suffix))
                    values.append(np.where(solved, 1.0, reward + payoff))
            schedules[mask] = [((), solved.astype(float)), *zip(plans, values)]
            if not edges or solved.all():
                continue

            # Supervised labels get the best continuation in each training
            # world. Bellman targets instead use a continuation estimated
            # from other vessels at the next observation.
            x = np.asarray([features(s) for s, done in zip(states[mask], solved) if not done])
            expert = np.column_stack([r + optimal[c][~solved] for _, c, r in edges])
            targets = np.column_stack([r + fitted[c][~solved] for _, c, r in edges])
            optimal[mask][~solved] = np.maximum(0, expert.max(axis=1))
            weights = _neighbors(x, x, k, group_ids[~solved])
            fitted[mask][~solved] = np.maximum(0, (weights @ targets).max(axis=1))
            returns = np.column_stack(values)[~solved]
            actions = tuple(a for a, _, _ in edges)
            self.models[mask] = Model(actions, x, expert, targets, plans, returns)
            if mask == 0:
                idx = _best(returns.mean(axis=0))
                self.fixed = plans[idx] if idx is not None else ()

    def choose(self, state, method):
        if method == "fixed":
            return next((a for a in self.fixed if a in state.calls), "abstain")
        if method == "knn_static":
            # Recompute the same plan from the starting observation only.
            start = initial(state.question, self.budget, state.prices)
            plan = self._plan(start)
            return next((a for a in plan if a in state.calls), "abstain")
        if method == "knn_replan":
            plan = self._plan(state)
            return plan[0] if plan else "abstain"
        model = self.models.get(state.mask)
        if model is None:
            return "abstain"
        weights = _neighbors(model.x, np.asarray([features(state)]), self.k)[0]
        labels = {"supervised": model.supervised, "fitted_q": model.fitted}[method]
        idx = _best(weights @ labels)
        return model.actions[idx] if idx is not None else "abstain"

    def _plan(self, state):
        model = self.models.get(state.mask)
        if model is None:
            return ()
        weights = _neighbors(model.x, np.asarray([features(state)]), self.k)[0]
        idx = _best(weights @ model.returns)
        return model.plans[idx] if idx is not None else ()

    def policies(self):
        return {name: guarded(lambda s, m=name: self.choose(s, m))
                for name in ("fixed", "knn_static", "knn_replan", "supervised", "fitted_q")}


def train_q(train, budget, *, prices=Prices(), episodes=2000, seed=0):
    """Tabular off-policy learning from actual rollouts, without oracle labels."""
    if episodes < 1 or not train:
        raise ValueError("Positive episode count and training data required")
    rng = Random(seed)
    envs = [ToolEnv(x, budget, prices) for x in train]
    table = {}

    def key(state):
        # Per-source bins retain zero, low, moderate and high event rates.
        return state.mask, tuple(0 if cell.low == 0 else 1 if cell.low * 10 < n
                                 else 2 if cell.low * 2 < n else 3
                                 for cell, n in zip(state.cells, state.question.sizes))

    def estimates(state):
        return table.setdefault(key(state), {action: 0.1 for action in state.calls})

    for _ in range(episodes):
        env = rng.choice(envs)
        state = env.reset()
        while state.calls and not state.proof:
            q = estimates(state)
            action = rng.choice(state.calls) if rng.random() < 0.2 else max(q, key=q.get)
            step = env.step(action)
            state = step.observation
            if state.proof or not state.calls:
                future = env.step(state.proof or "abstain").reward
            else:
                future = max(0, max(estimates(state).values()))
            q[action] += 0.15 * (step.reward + future - q[action])

    def choose(state):
        q = table.get(key(state), {})
        action = max(state.calls, key=lambda a: q.get(a, 0.1))
        return action if q.get(action, 0.1) > 0 else "abstain"
    return guarded(choose)
