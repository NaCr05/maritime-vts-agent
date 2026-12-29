"""Train three residual heads jointly on fixed-spend full-day rollouts."""
from itertools import product

import numpy as np

from . import env, policy

POLICIES = ("greedy", "soft", "myopic", "actor_critic")
SEEDS = (11, 23, 37, 47, 61)
TAPES = (701, 703, 709)
VALID_TAPES = (503, 509)
EPOCHS = 4
LAMBDA = .93
RIDGE = .25
OFFSETS = (-.8, 0., .8)


def validate(days, task, profile, table, actor):
    rows = [env.rollout(d, task, profile, tape, table, actor)
            for d, tape in zip(days, VALID_TAPES, strict=True)]
    return {k: sum(r[k] for r in rows) for k in
            ("n", "miss", "false_alarm", "ticks", "positive", "full_n", "loss", "queries")}


def objective(r):
    # Half full-desk cost, half classification and waiting on new identities.
    if not r["n"] or not r["full_n"]:
        raise ValueError("Missing validation support")
    return .5 * (r["loss"] / r["full_n"] +
                 (4 * r["miss"] + r["false_alarm"] + .02 * r["ticks"]) / r["n"])


def select(history):
    return min(range(len(history)), key=lambda i: (objective(history[i]["metrics"]), i))


def calibrate(days, task, profile, table):
    history = []
    for delay, alarm in product(OFFSETS, repeat=2):
        actor = policy.BASE.copy()
        actor[1:, 0] = delay, alarm
        history.append(dict(weights=actor.tolist(), metrics=validate(days, task, profile, table, actor)))
    return dict(history=history, choice=select(history))


def advantages(trajectories, critic, horizon):
    """TD residuals on the previous critic. No return crosses the UTC boundary."""
    x = np.stack([t.states for t in trajectories])
    reward = np.stack([t.shaped for t in trajectories])
    value = x @ critic
    advantage = reward - value
    advantage[:, :-1] += horizon * value[:, 1:]
    for i in range(advantage.shape[1] - 2, -1, -1):
        advantage[:, i] += horizon * LAMBDA * advantage[:, i + 1]
    design = x.reshape(-1, x.shape[-1])
    y = (advantage + value).ravel()
    fit = np.linalg.solve(design.T @ design + RIDGE * np.eye(len(critic)), design.T @ y)
    return advantage, .5 * (critic + fit)


def learn(days, valid, task, profile, seed, table, initial, *, horizon, epochs=EPOCHS):
    """On-policy GAE with two days per update, plus a zero-horizon ablation."""
    if horizon not in (0, 1) or not len(days) or len(days) % 2:
        raise ValueError("Need complete day pairs and a supported horizon")
    initial = np.asarray(initial, dtype=float)
    actor = initial.copy()
    critic = np.zeros(15)
    first, second = np.zeros_like(actor), np.zeros_like(actor)
    history = []
    updates = 0
    for epoch in range(epochs):
        order = np.random.default_rng([seed, epoch]).permutation(len(days))
        for pair in order.reshape(-1, 2):
            episodes = []
            for i in pair:
                tape = 10000 + epoch * len(days) + int(i)
                rng = np.random.default_rng([seed, tape])
                _, path = env.rollout(days[i], task, profile, tape, table, actor, rng=rng)
                episodes.append(path)
            adv, critic = advantages(episodes, critic, horizon)
            score = np.stack([p.scores for p in episodes])
            grad = (score * adv[:, :, None, None]).mean((0, 1))
            # Adam ascent with a bounded residual around the supervised model.
            updates += 1
            first = .9 * first + .1 * grad
            second = .99 * second + .01 * grad ** 2
            step = (first / (1 - .9 ** updates)) / (np.sqrt(second / (1 - .99 ** updates)) + 1e-7)
            actor = np.clip(actor + .035 * step, initial - .6, initial + .6)
        actor = actor.round(10)
        history.append(dict(weights=actor.tolist(), critic=critic.round(10).tolist(), updates=updates,
                            metrics=validate(valid, task, profile, table, actor)))
    return dict(history=history, choice=select(history))
