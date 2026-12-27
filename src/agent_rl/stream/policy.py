"""Undiscounted, finite-horizon fitted Q iteration on exogenous stream replays."""
from functools import lru_cache
from itertools import combinations, product

import numpy as np

from .env import (BUDGET, DEADLINE, SCENARIOS, Stream, bulletin, failure,
                  inspect, target, terminal_cost)

K = 40
SEEDS = (11, 23, 37, 47, 61)
SIGNAL = {"silent": 1, "below3": 2, "moving": 3}
PRICES = SCENARIOS["nominal"]
SEARCH = ("one_step", "rl", "no_wait", "no_query", "no_early")
POLICIES = ("immediate", "deadline", "fixed", "adaptive_sl", *SEARCH)


def _detail(reply):
    if reply == "failed":
        return 0
    speed = 5 if reply.last is None else reply.last
    density = int(reply.reports >= 4) + int(reply.reports >= 8)
    return 1 + speed + 6 * density + 18 * (reply.silence >= 3) + 36 * (reply.low >= 3)


def _key(signals, replies, tick):
    # Most recent bulletin then paid evidence, proceeding backward in time.
    # No missing response is encoded for unattempted queries. Layers already
    # distinguish the attempt schedule, including failed calls.
    key = 0
    for t in range(tick, -1, -1):
        key = key * 128 + signals[t]
        if t in replies:
            key = key * 128 + replies[t]
    return key


class Neighbors:
    """kNN regression under longest common prefix distance, sharing boundary ties."""

    def __init__(self, codes, depth, targets):
        self.k = min(K, len(codes))
        self.levels = []
        # Include the empty prefix, so even unseen histories have neighbors.
        for _ in range(depth + 1):
            keys, ix, counts = np.unique(codes, return_inverse=True, return_counts=True)
            ix = ix.ravel()
            sums = np.column_stack([np.bincount(ix, weights=col) for col in targets.T])
            self.levels.append({int(key): (int(n), row)
                                for key, n, row in zip(keys, counts, sums)})
            codes = codes // 128

    def predict(self, code):
        count, total = 0, 0
        for level in self.levels:
            if code in level:
                n, sums = level[code]
                if n >= self.k:
                    weight = (self.k - count) / (n - count)
                    return (total + weight * (sums - total)) / self.k
                count, total = n, sums
            code //= 128
        raise RuntimeError("Empty training layer")


def _branches(tick, paid):
    if tick < DEADLINE:
        yield "wait", PRICES.wait, (tick + 1, paid)
    if tick not in paid and len(paid) < BUDGET:
        yield "query", PRICES.query, (tick, (*paid, tick))


def _allowed(policy, action, tick):
    if policy == "no_wait":
        return action != "wait"
    if policy == "no_query":
        return action != "query"
    if policy == "no_early" and tick < DEADLINE:
        return action in ("wait", "query")
    return True


def _fit_layer(signals, details, outcomes, tick, paid, values):
    codes = _key(signals, {t: details[t] for t in paid}, tick)
    targets = {("stop", action): [terminal_cost(PRICES, tick, y, action == "alert")
                                  for y in outcomes] for action in ("clear", "alert")}
    for action, fee, successor in _branches(tick, paid):
        for policy in SEARCH:
            if _allowed(policy, action, tick):
                # One-step planning assumes an immediate classification at the
                # next state. The other policies bootstrap their own best value.
                follow = "stop" if policy == "one_step" else policy
                targets[policy, action] = fee + values[successor][follow]
    model = Neighbors(codes, tick + 1 + len(paid), np.column_stack(list(targets.values())))
    keys, ix = np.unique(codes, return_inverse=True)
    fitted = np.array([model.predict(int(key)) for key in keys])[ix.ravel()]
    columns = {}
    for policy in ("stop", *SEARCH):
        columns[policy] = {a: i for i, (p, a) in enumerate(targets)
                           if p in ("stop", policy) and _allowed(policy, a, tick)}
        values[tick, paid][policy] = fitted[:, list(columns[policy].values())].min(axis=1)
    return model, columns


def fit(train, task, seed):
    """Replay every feasible wait/query branch, never branching on a hidden label."""
    if not train:
        raise ValueError("No training episodes")
    ix = np.random.default_rng(seed).permutation(len(train))[:max(1, len(train) * 9 // 10)]
    cases = [train[i] for i in ix]
    outcomes = [target(c.minutes, task) for c in cases]
    signals, details = [], []
    for t in range(DEADLINE + 1):
        blocks = [c.minutes[t * 10:t * 10 + 10] for c in cases]
        signals.append(np.array([SIGNAL[bulletin(b)] for b in blocks], dtype=np.int64))
        details.append(np.array([0 if failure(c.case_id, t, seed, PRICES) else _detail(inspect(b))
                                 for c, b in zip(cases, blocks)], dtype=np.int64))
    layers, values = {}, {}
    for t in reversed(range(DEADLINE + 1)):
        # A query consumes budget without advancing time. Fit the more spent
        # layers first, so both possible successors have already been fitted.
        for spent in reversed(range(BUDGET + 1)):
            for paid in combinations(range(t + 1), spent):
                values[t, paid] = {}
                layers[t, paid] = _fit_layer(signals, details, outcomes, t, paid, values)

    @lru_cache(maxsize=32768)
    def estimate(state):
        replies = {t: _detail(x) for t, x in state.replies}
        code = _key([SIGNAL[b] for b in state.bulletins], replies, state.tick)
        model, columns = layers[state.tick, tuple(replies)]
        return model.predict(code), columns

    return estimate


def choose(estimate, policy, state, setting=None):
    losses, columns = estimate(state)
    stop = min(columns["stop"], key=lambda a: losses[columns["stop"][a]])
    if policy in SEARCH:
        return min(columns[policy], key=lambda a: losses[columns[policy][a]])
    if policy == "immediate":
        return stop
    if policy == "deadline":
        return "wait" if state.tick < DEADLINE else stop
    if policy == "fixed":
        end, query = setting
        if state.tick < end:
            return "wait"
        return "query" if query and "query" in state.legal else stop
    if policy == "adaptive_sl":
        threshold, query_from = setting
        # Stop at sufficiently low estimated classification risk. The delay
        # already incurred applies to both labels and should not affect confidence.
        risk = losses[columns["stop"][stop]]
        p = losses[columns["stop"]["clear"]] / (PRICES.miss + PRICES.delay * state.tick)
        if risk - p * PRICES.delay * state.tick <= threshold:
            return stop
        if state.tick >= query_from and "query" in state.legal:
            return "query"
        return "wait" if state.tick < DEADLINE else stop
    raise ValueError(policy)


def tune(estimate, validation, task):
    """Validation-only stopping schedules, with a separate shared fault tape."""
    if not validation:
        raise ValueError("No validation episodes")

    def loss(policy, setting):
        total = 0
        for case in validation:
            env = Stream(case, task, tape=101)
            while env.alert is None:
                env.act(choose(estimate, policy, env.state, setting))
            while env.outcome is None:
                env.advance()
            total += env.cost
        return total

    grid = {"fixed": product(range(DEADLINE + 1), (False, True)),
            "adaptive_sl": product((0, 50, 100, 200, 300, 400, 500, 650, 800), (0, 2, 4, 5, 6))}
    return {p: min(options, key=lambda s: loss(p, s)) for p, options in grid.items()}
