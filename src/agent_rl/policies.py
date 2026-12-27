"""Guarded query policies for the five-window task, trained on disjoint vessels."""
from itertools import combinations
from random import Random

import numpy as np

from .env import Action, Observation, WindowEnv


def guarded(choose):
    """All query selectors share the same evidence gate and feasibility check."""
    def act(state: Observation) -> Action:
        if state.proof:
            return state.proof
        if not state.queries:
            return "abstain"
        # Even if the next samples are all positive (or all negative), can
        # either bound reach the required side of the threshold?
        capacity = sum(sorted((state.sizes[i] for i in state.queries), reverse=True)[:state.remaining])
        lower, upper = state.bounds
        if lower + capacity < state.required <= upper - capacity:
            return "abstain"
        return choose(state)
    return act


def by_order(order):
    return guarded(lambda state: next(i for i in order if i in state.queries))


def _bins(state):
    # Four equally spaced bins per visible fraction. Keep the visibility mask.
    return (state.remaining, tuple(None if k is None else min(3, 4 * k // n)
                                   for k, n in zip(state.low, state.sizes)))


def train_q_learning(train, budget, *, seed, episodes, threshold=0.5, cost=0.02):
    """Off-policy tabular Q-learning with an explicit zero-value abstention."""
    if not train or episodes < 1:
        raise ValueError("Q-learning requires examples and a positive episode count")
    rng = Random(seed)
    envs = [WindowEnv(x, budget, threshold=threshold, cost=cost) for x in train]
    table = {}

    def values(state):
        return table.setdefault(_bins(state), {i: 0.1 for i in state.queries})

    for _ in range(episodes):
        env = rng.choice(envs)
        state = env.reset()
        while state.queries and not state.proof:
            q = values(state)
            action = rng.choice(state.queries) if rng.random() < 0.2 else max(q, key=q.get)
            step = env.step(action)
            state = step.observation
            if state.proof or not state.queries:
                future = env.step(state.proof or "abstain").reward
            else:
                future = max(0.0, max(values(state).values()))
            q[action] += 0.15 * (step.reward + future - q[action])

    def choose(state):
        q = table.get(_bins(state), {})
        best = max(state.queries, key=lambda i: q.get(i, 0.1))
        return best if q.get(best, 0.1) > 0 else "abstain"
    return guarded(choose)


def _near(distances, k):
    """Include all ties at the k-th squared Euclidean distance."""
    j = min(k, distances.shape[-1]) - 1
    cutoff = np.partition(distances, j, axis=-1)[..., j, None]
    return distances <= cutoff + 1e-13


def _features(state, seen):
    return np.array([state.low[i] / state.sizes[i] for i in (0, *seen)])


def _add(seen, query):
    return tuple(sorted((*seen, query)))


class QueryPolicies:
    """Fit one budget and threshold. The public policies consume observations only.

    State representation for regression: indices of visible windows plus their
    low-speed fractions. The exact count bounds still govern final decisions.
    """

    def __init__(self, train, budget, *, threshold=0.5, cost=0.02, k=10):
        if not train or type(k) is not int or k < 1:
            raise ValueError("Provide training cases and k >= 1")
        width = len(train[0].sizes)
        if type(budget) is not int or not 1 <= budget < width or any(len(c.sizes) != width for c in train):
            raise ValueError("Need a fixed window count and 1 <= budget < window count")
        self.k = k
        self.windows = tuple(range(1, width))
        self.plans = tuple(combinations(self.windows, budget))
        self.fractions = np.array([x.low for x in train]) / np.array([x.sizes for x in train])
        self.solved = {}
        self.models = {}
        # Every subset is a reachable state. Querying i always leads to the
        # same subset irrespective of order, so one backwards sweep suffices.
        fitted, optimal = {}, {}
        for depth in range(budget, -1, -1):
            for seen in combinations(self.windows, depth):
                solved = np.array([
                    WindowEnv(x, budget - depth, threshold=threshold, cost=cost,
                              initial=(0, *seen)).reset().proof is not None
                    for x in train
                ])
                if depth == budget:
                    self.solved[seen] = solved
                    fitted[seen] = optimal[seen] = solved.astype(float)
                    continue

                # Solved states terminate with +1. For the others we can
                # abstain for 0 or acquire a window for -cost + V(next).
                actions = tuple(i for i in self.windows if i not in seen)
                children = [_add(seen, i) for i in actions]
                fitted[seen] = solved.astype(float)
                optimal[seen] = solved.astype(float)
                if solved.all():
                    continue
                x = self.fractions[~solved][:, (0, *seen)]
                y = np.column_stack([fitted[c][~solved] for c in children]) - cost
                # Supervised control knows the best continuation *of each
                # training case*. Fitted Q backs up a policy on observations.
                expert = np.column_stack([optimal[c][~solved] for c in children]) - cost
                self.models[seen] = (actions, x, y, expert)
                distances = ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
                weights = _near(distances, k).astype(float)
                q = (weights @ y) / weights.sum(axis=1, keepdims=True)
                fitted[seen][~solved] = np.maximum(0, q.max(axis=1))
                optimal[seen][~solved] = np.maximum(0, expert.max(axis=1))

    def _plan(self, state, adaptive):
        seen = tuple(i for i in self.windows if state.low[i] is not None)
        features = seen if adaptive else ()
        x = self.fractions[:, (0, *features)]
        neighbors = _near(((x - _features(state, features)) ** 2).sum(axis=1), self.k)
        allowed = set(seen + state.queries)
        choices = [p for p in self.plans if set(seen) <= set(p) <= allowed]
        if not choices:
            return state.queries[0]
        best = max(choices, key=lambda p: self.solved[p][neighbors].sum())
        return next(i for i in best if i in state.queries)

    def _value_action(self, state, supervised):
        seen = tuple(i for i in self.windows if state.low[i] is not None)
        if seen not in self.models:
            return state.queries[0]
        actions, x, y, expert = self.models[seen]
        neighbors = _near(((x - _features(state, seen)) ** 2).sum(axis=1), self.k)
        values = (expert if supervised else y)[neighbors].mean(axis=0)
        value, action = max(((values[j], i) for j, i in enumerate(actions) if i in state.queries),
                            key=lambda pair: round(float(pair[0]), 12))
        return action if value > 1e-12 else "abstain"

    def policies(self):
        return {
            "knn_static": guarded(lambda s: self._plan(s, False)),
            "knn_replan": guarded(lambda s: self._plan(s, True)),
            "supervised": guarded(lambda s: self._value_action(s, True)),
            "fitted_q": guarded(lambda s: self._value_action(s, False)),
        }
