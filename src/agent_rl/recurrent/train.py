"""Primal-dual policy gradients under four group-conditional error constraints."""
from dataclasses import replace
from itertools import product

import numpy as np

from ..traffic import train as base
from . import controller as c, env

POLICIES = ("soft", "actor_critic", "rec_soft", "rec_myopic", "rec_ac", "guard", "rec_dual")
LEARN = ("rec_dual", "rec_ac", "rec_myopic")
EPOCHS = 4
STEP = 6.
MAX_DUAL = 4.
LIMITS = ("fnr", "fpr", "bg_fnr", "bg_fpr")
GRID = tuple(product((-.6, .2, 1.), (-4., -2., 0., 2., 4.)))


def error_counts(row):
    return np.array([row["miss"], row["false_alarm"], row["full_miss"] - row["miss"],
                     row["full_false_alarm"] - row["false_alarm"]])


def summarize(rows):
    n, y, fleet, pos, ticks, loss = (
        sum(r[k] for r in rows) for k in ("n", "positive", "full_n", "full_positive", "ticks", "loss"))
    den = [y, n - y, pos - y, fleet - pos - n + y]
    if min(den) <= 0:
        raise ValueError("Need validation positives and negatives in both groups")
    errors = sum(error_counts(r) for r in rows)
    return dict(errors=errors.tolist(), support=den, rates=(errors / den).tolist(),
                delay=10 * ticks / n, loss=loss / fleet)


def validation(days, task, profile, table, model):
    return summarize([env.rollout(d, task, profile, tape, table, model)
                      for d, tape in zip(days, base.VALID_TAPES, strict=True)])


def select_soft(candidates):
    def key(i):
        r = candidates[i]
        return sum(r["rates"]) / 4 + .04 * r["delay"] / 50 + .1 * r["loss"], i
    return min(range(len(candidates)), key=key)


def calibrate(valid, task, profile, table):
    rows = [validation(valid, task, profile, table, c.initial(0, offset)) for offset in GRID]
    return dict(candidates=rows, choice=select_soft(rows))


def exceeds(current, target):
    if current["support"] != target["support"]:
        raise ValueError("Changed validation population")
    return max(0., max(x - y for x, y in zip(current["rates"], target["rates"], strict=True)))


def choose(history, target):
    """Rank all learned arms alike. Keep infeasible raw results visible."""
    def key(i):
        r = history[i]["metrics"]
        return not eligible(r, target), exceeds(r, target), r["delay"], r["loss"], i
    return min(range(len(history)), key=key)


def eligible(row, target):
    return (exceeds(row, target) == 0 and row["delay"] < target["delay"]
            and row["loss"] <= target["loss"])


def dual_update(prices, paths, references, enabled=True):
    """Compare conditional errors with the paired deterministic GRU teacher."""
    if not all(np.array_equal(p.support, q.support)
               for p, q in zip(paths, references, strict=True)):
        raise ValueError("Unpaired training support")
    den = sum(p.support for p in paths)
    if min(den) <= 0:
        raise ValueError("Empty constraint denominator")
    diffs = [p.errors - q.errors for p, q in zip(paths, references, strict=True)]
    gap = sum(d.sum(0) for d in diffs) / den
    # Multiply the mean-rate Lagrangian by the pair's fleet size. The reference
    # trajectory is action-independent, so it acts as a control variate.
    scale = prices * den.sum() / den
    shaped = [replace(p, shaped=p.shaped - d @ scale)
              for p, d in zip(paths, diffs, strict=True)]
    new = np.clip(prices + STEP * gap, 0., MAX_DUAL) if enabled else np.zeros(4)
    return shaped, new, gap


def gradient(paths, advantage, actor, memory):
    """Differentiate log action probabilities through the whole desk history."""
    score = np.stack([p.scores for p in paths]) * advantage[:, :, None, None]
    recurrent = np.zeros_like(memory)
    for p, a in zip(paths, advantage, strict=True):
        # Each hidden feature is h * (value + .2), where local features
        # 3 and 0 are value and the intercept. Recover its score before h.
        interaction = p.scores[:, :, 3] + .2 * p.scores[:, :, 0]
        upstream = (interaction @ actor[:, c.LOCAL:]) * a[:, None]
        recurrent += c.bptt(p.inputs, p.states[:, c.DESK:], memory, upstream)
    return score.mean((0, 1)), recurrent / np.prod(score.shape[:2])


def references(training, task, profile, table, soft):
    return [env.rollout(d, task, profile, 11000 + i, table, soft, trace=True)[1]
            for i, d in enumerate(training)]


def learn(training, valid, task, profile, table, calibration, reference, name, seed, epochs=EPOCHS):
    if name not in LEARN or len(training) % 2 or len(training) != len(reference):
        raise ValueError("Invalid model or day pairs")
    horizon = int(name != "rec_myopic")
    constrained = name != "rec_ac"
    start = calibration["choice"]
    target = calibration["candidates"][start]
    actor, memory = c.initial(seed, GRID[start])
    origin = actor.copy(), memory.copy()
    actor[:, c.LOCAL:] = np.random.default_rng(seed + 40).normal(0, .01, (3, c.HIDDEN))
    critic = np.zeros(c.DESK + c.HIDDEN)
    first = [np.zeros_like(x) for x in origin]
    second = [np.zeros_like(x) for x in origin]
    prices = np.zeros(4)
    history, steps = [], []
    for epoch in range(epochs):
        order = np.random.default_rng([seed, epoch]).permutation(len(training))
        for pair in order.reshape(-1, 2):
            paths = []
            for i in pair:
                rng = np.random.default_rng([seed, epoch, int(i)])
                _, path = env.rollout(training[i], task, profile, 11000 + int(i), table,
                                      (actor, memory), rng=rng)
                paths.append(path)
            adjusted, updated, gap = dual_update(prices, paths, [reference[i] for i in pair], constrained)
            adv, critic = base.advantages(adjusted, critic, horizon)
            grads = gradient(paths, adv, actor, memory)
            steps.append(dict(pair=pair.tolist(), gap=gap.tolist(), prices=updated.tolist()))
            prices = updated
            t = len(steps)
            for j, w in enumerate((actor, memory)):
                first[j] = .9 * first[j] + .1 * grads[j]
                second[j] = .99 * second[j] + .01 * grads[j] ** 2
                m = first[j] / (1 - .9 ** t)
                v = second[j] / (1 - .99 ** t)
                step = (.018, .008)[j] * m / (np.sqrt(v) + 1e-7)
                bound = (.3, .15)[j]
                w[:] = np.clip(w + step, origin[j] - bound, origin[j] + bound)
        actor, memory = actor.round(10), memory.round(10)
        row = validation(valid, task, profile, table, (actor, memory))
        history.append(dict(metrics=row, actor=actor.tolist(), memory=memory.tolist(),
                            critic=critic.round(10).tolist(), feasible=eligible(row, target)))
    return dict(history=history, steps=steps, choice=choose(history, target))
