"""Cost-conditioned fitted Q and a vessel-cross-fitted value-of-information gate."""
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np

from .env import BUDGET, DEADLINE, bulletin, failure, inspect, target
from .policy import SIGNAL, Neighbors, _detail, _key

# Costs are in thousandths. The miss surcharge is for optimization only.
PENALTIES = (0, 1000, 2000, 4000, 8000, 12000)
CAPS = {"slow": (0.12, 0.30), "sparse": (0.45, 0.15)}
FOLDS = 3
ACTIONS = ("clear", "alert", "wait", "query")
CLEAR, ALERT, WAIT, QUERY = range(4)
UNAVAILABLE = 1_000_000
VALIDATION_TAPE = 101


def layers():
    for tick in reversed(range(DEADLINE + 1)):
        for spent in reversed(range(BUDGET + 1)):
            for paid in combinations(range(tick + 1), spent):
                yield tick, paid


def _successors(tick, paid, prices):
    if tick < DEADLINE:
        yield WAIT, prices.wait, (tick + 1, paid)
    if len(paid) < BUDGET and tick not in paid:
        yield QUERY, prices.query, (tick, (*paid, tick))


def histories(cases, tape, prices):
    """The same observed history encoding as the original fitted Q baseline."""
    signals, replies = [], []
    for tick in range(DEADLINE + 1):
        blocks = [case.minutes[tick * 10:tick * 10 + 10] for case in cases]
        signals.append(np.array([SIGNAL[bulletin(b)] for b in blocks], dtype=np.int64))
        replies.append(np.array([
            0 if failure(case.case_id, tick, tape, prices) else _detail(inspect(block))
            for case, block in zip(cases, blocks)], dtype=np.int64))
    return {(tick, paid): _key(signals, {t: replies[t] for t in paid}, tick)
            for tick, paid in layers()}


def _predict(model, keys, width):
    codes, restore = np.unique(keys, return_inverse=True)
    output = np.stack([model.predict(int(x)) for x in codes])
    return output[restore.ravel()].reshape(len(keys), len(PENALTIES), width)


def _terminals(labels, prices, tick):
    result = np.full((len(labels), len(PENALTIES), 4), UNAVAILABLE, dtype=float)
    delay = tick * prices.delay
    result[:, :, CLEAR] = labels[:, None] * (prices.miss + np.array(PENALTIES) + delay)
    result[:, :, ALERT] = np.where(labels, delay, 1000)[:, None]
    return result


def _take(costs, actions):
    return np.take_along_axis(costs, actions[:, :, None], axis=2)[:, :, 0]


def _fold(codes, labels, train, held, prices):
    """Fit *all* backups on the complement. Score actions on independent paths.

    For a held vessel we can replay each possible first action. Subsequent
    decisions always come from that fold's planner. Never take a minimum over
    realized costs, which would give the policy access to the final outcome.
    """
    fitted, realized = {}, {}
    for key in layers():
        tick, paid = key
        train_costs = _terminals(labels[train], prices, tick)
        held_costs = _terminals(labels[held], prices, tick)
        for action, fee, nxt in _successors(tick, paid, prices):
            train_costs[:, :, action] = fee + fitted[nxt]
            held_costs[:, :, action] = fee + realized[nxt]
        model = Neighbors(codes[key][train], tick + 1 + len(paid),
                          train_costs.reshape(len(train), -1))
        q = _predict(model, codes[key], 4)
        fitted[key] = q[train].min(axis=2)
        choices = q[held].argmin(axis=2)
        realized[key] = _take(held_costs, choices)
        if len(paid) < BUDGET and tick not in paid:
            fallback = q[held, :, :QUERY].argmin(axis=2)
            yield key, _take(held_costs, fallback) - held_costs[:, :, QUERY]


def cross_fit(codes, labels, prices):
    """Rows have already been permuted by seed. Each row is one unique vessel."""
    rows = np.arange(len(labels))
    if len(rows) < FOLDS:
        raise ValueError("Need one distinct vessel per fold")
    gains = {}
    for held in np.array_split(rows, FOLDS):
        train = np.setdiff1d(rows, held, assume_unique=True)
        for key, gain in _fold(codes, labels, train, held, prices):
            if key not in gains:
                gains[key] = np.empty((len(rows), len(PENALTIES)))
            gains[key][held] = gain
    return gains


def fit_risk(train, task, seed, prices):
    """One shared table for every miss surcharge, both planners and supervised SL."""
    if len({c.case_id for c in train}) != len(train):
        raise ValueError("Repeated training vessel")
    ix = np.random.default_rng(seed).permutation(len(train))[:len(train) * 9 // 10]
    cases = [train[i] for i in ix]
    labels = np.array([target(c.minutes, task) for c in cases], dtype=bool)
    codes = histories(cases, seed, prices)
    gains = cross_fit(codes, labels, prices)
    models, values = {}, {}
    for key in layers():
        tick, paid = key
        costs = _terminals(labels, prices, tick)
        for action, fee, nxt in _successors(tick, paid, prices):
            costs[:, :, action] = fee + values[nxt]
        # The fifth channel estimates the net gain of a query followed by the
        # ungated policy. It does not change the comparator's Bellman backups.
        gain = gains.get(key, np.zeros_like(costs[:, :, CLEAR]))
        targets = np.concatenate((costs, gain[:, :, None]), axis=2)
        model = Neighbors(codes[key], tick + 1 + len(paid), targets.reshape(len(cases), -1))
        models[key] = model
        values[key] = _predict(model, codes[key], 5)[:, :, :4].min(axis=2)
    return models


@dataclass(frozen=True)
class Rule:
    kind: str
    penalty: int
    threshold: int = 0
    query_from: int = 0


SL_GRID = tuple(product((0, 50, 100, 200, 300, 400, 500, 650, 800), (0, 2, 4, 5, 6)))
RULES = (tuple(Rule("rl", p) for p in PENALTIES)
         + tuple(Rule("gated", p) for p in PENALTIES)
         + tuple(Rule("sl", p, threshold, start) for p in PENALTIES for threshold, start in SL_GRID))


def choices(q, tick, prices, *, can_query):
    """Vectorize all validation rules. Rows are states, columns follow RULES."""
    stop = q[:, :, :2].argmin(axis=2)
    # Use the exact action mask. Interpolating a constant cost at a tied
    # neighborhood boundary can round the sentinel below its original value.
    fallback = q[:, :, :QUERY].argmin(axis=2) if tick < DEADLINE else stop
    prior = np.take_along_axis(q, fallback[:, :, None], axis=2)[:, :, 0]
    base = np.where(can_query & (q[:, :, QUERY] < prior), QUERY, fallback)
    gated = np.where(q[:, :, 4] > 0, base, fallback)
    # Remove the accrued delay before thresholding pure classification risk.
    p = q[:, :, CLEAR] / (prices.miss + np.array(PENALTIES) + prices.delay * tick)
    risk = q[:, :, :2].min(axis=2) - p * prices.delay * tick
    thresholds, starts = np.array(SL_GRID).T
    unsure = risk[:, :, None] > thresholds
    query_ok = can_query & (starts <= tick)
    other = WAIT if tick < DEADLINE else stop[:, :, None]
    sl = np.where(unsure, np.where(query_ok, QUERY, other), stop[:, :, None])
    return np.concatenate((base, gated, sl.reshape(len(q), -1)), axis=1)


def decide(models, prices):
    """Cache only public histories. The returned function accepts no vessel ID."""
    cache = {}

    def act(state, column, blocked=False):
        replies = {t: _detail(x) for t, x in state.replies}
        key = state.tick, tuple(replies)
        code = _key([SIGNAL[b] for b in state.bulletins], replies, state.tick)
        slot = key, code, blocked
        if slot not in cache:
            q = models[key].predict(code).reshape(1, len(PENALTIES), 5)
            allowed = not blocked and "query" in state.legal
            cache[slot] = choices(q, state.tick, prices, can_query=allowed)[0].astype(np.int8)
        return ACTIONS[cache[slot][column]]

    return act


def validation_paths(models, cases, prices):
    """Evaluate every rule on tape 101. Encode the stopping time, calls and alert.

    No labels enter this pass. Each rule follows its own actions through the
    tree. The same choices() function runs at test time, one history at a time.
    """
    codes = histories(cases, VALIDATION_TAPE, prices)
    results = {}
    for key in layers():
        tick, paid = key
        q = _predict(models[key], codes[key], 5)
        actions = choices(q, tick, prices, can_query=len(paid) < BUDGET and tick not in paid)
        stop = 2 * (tick * (BUDGET + 1) + len(paid)) + (actions == ALERT)
        for action, _, nxt in _successors(tick, paid, prices):
            stop = np.where(actions == action, results[nxt], stop)
        results[key] = stop.astype(np.int8)
    stop = results[0, ()]
    return (stop // 2) // (BUDGET + 1), (stop // 2) % (BUDGET + 1), (stop % 2).astype(bool)


def select(models, validation, task, prices):
    """Prefer feasibility, then smallest unpenalized loss, then the grid order."""
    labels = np.array([target(c.minutes, task) for c in validation], dtype=bool)
    if not labels.any() or labels.all():
        raise ValueError("Need both classes for validation")
    tick, calls, alerts = validation_paths(models, validation, prices)
    fnr = (~alerts[labels]).mean(axis=0)
    fpr = alerts[~labels].mean(axis=0)
    fn_cap, fp_cap = CAPS[task]
    violation = np.maximum(0, fnr - fn_cap) + np.maximum(0, fpr - fp_cap)
    costs = tick.astype(np.int64) * prices.wait + calls.astype(np.int64) * prices.query
    costs += np.where(labels[:, None], prices.delay * tick.astype(np.int64) + prices.miss * (~alerts),
                      1000 * alerts)
    loss = costs.mean(axis=0) / 1000
    selected, audit = {}, {}
    for name, kind in (("voi", "gated"), ("risk_rl", "rl"), ("risk_sl", "sl"),
                       ("risk_voi", "gated")):
        indices = [i for i, rule in enumerate(RULES)
                   if rule.kind == kind and (name != "voi" or not rule.penalty)]
        best = min(indices, key=lambda i: (violation[i], loss[i]))
        selected[name] = best
        audit[name] = dict(rule=vars(RULES[best]), loss=float(loss[best]),
                           fnr=float(fnr[best]), fpr=float(fpr[best]),
                           feasible=bool(violation[best] == 0))
    return selected, audit
