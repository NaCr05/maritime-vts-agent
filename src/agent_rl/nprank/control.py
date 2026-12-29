"""Full-episode policy search with common randomness and 2x2 head interventions."""
import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from ..scheduling import benchmark as prev, env, metrics, recall
from . import rank

SEEDS, TAPES = prev.t.SEEDS, prev.t.TAPES
EPOCHS, EPS, STEP, BOUND = 2, .035, .010, .22
SIGNS = ((-1, -1), (1, -1), (-1, 1), (1, 1))


def intervene(reference, learned, query, stop):
    """Switch decision rules, never splice realized actions from another path."""
    actor = reference[0].copy()
    if np.any(actor[:, env.c.LOCAL:]):
        raise ValueError("Supervised reference must be memory-independent")
    for j, enabled in enumerate((query, stop)):
        if enabled:
            actor[j] = learned[0][j]
    return actor, learned[1] if query or stop else reference[1]


def classify(panel, task, row, path, spec, *, ledger=False):
    """Replace the terminal readout. No schedule action depends on the alarm."""
    risk = rank.predict(rank.features(panel, path), spec["model"])
    threshold = spec["rule"]["threshold"]
    day = panel.day
    y, mask = day.labels[task], day.scored
    alert = risk >= threshold
    miss, false = y & ~alert, ~y & alert
    matched = recall.at_recall(risk, y, mask, env.TARGET)
    update = dict(row, miss=int(miss[mask].sum()), false_alarm=int(false[mask].sum()),
                  full_miss=int(miss.sum()), full_false_alarm=int(false.sum()))
    update.update({"roc_" + k: v for k, v in matched.items()})
    update["loss"] = round(row["loss"] + env.MISS*(update["full_miss"]-row["full_miss"])
                           + update["full_false_alarm"]-row["full_false_alarm"], 9)
    if not ledger:
        return update, None
    # The original dense training rewards are never used in this policy search.
    log = []
    terminal = env.MISS*miss + false + env.POS_WAIT*path.stop*y
    charges = np.bincount(day.arrival + 7, weights=terminal, minlength=145)
    load, last = 0., env.CLOCK.start - 1
    for now, grants, bought, waiting, _, cap in path.ledger:
        flags = tuple(np.flatnonzero(alert & (day.arrival + path.stop == now)).tolist())
        load *= .85 ** (now - last - 1)
        active = np.count_nonzero((day.arrival <= now) & (day.arrival + path.stop >= now)
                                  & (now - day.arrival < 5))
        extra, idle, load = env.resources(load, len(waiting), min(active, cap))
        charges[now] += env.QUERY * grants + env.WAIT * len(waiting) + extra + idle
        log.append((now, grants, bought, waiting, flags, cap))
        last = now
    return update, replace(path, charges=charges, risk=risk, ledger=log, shaped=None)


def cost(row):
    """Lower is better. Use both population rates, not raw alarm counts."""
    num, den = metrics.fraction(row)
    x = metrics.fields(num / den)
    return (.5 * (x["fpr"] + x["bg_fpr"]) + x["bg_fnr"]
            + .5 * (x["fixed_fnr"] + x["fixed_bg_fnr"])
            + .125 * (x["fixed_fpr"] + x["fixed_bg_fpr"])
            + .06 * (x["delay_seconds"] + x["bg_delay_seconds"]) / 3000.)


def effects(losses):
    """Average each sign contrast over both signs on the other head."""
    a, q, w, j = losses
    return np.array([q-a+j-w, w-a+j-q]) / 2


def update(actor, origin, direction, losses):
    derivative = effects(losses) / (2 * EPS)
    # Bounded descent on two simultaneous random-direction finite differences.
    step = STEP * np.tanh(derivative[:, None] / .035) * direction
    return np.clip(actor - step, origin - BOUND, origin + BOUND)


def fit(days, task, p, seed, table, spec, reference, warm):
    origin = reference[0]
    actor = origin + .5*(warm[0] - origin)
    memory = warm[1]
    steps = []
    for epoch in range(EPOCHS):
        rng = np.random.default_rng([9317, seed, epoch])
        for i in rng.permutation(len(days)):
            direction = rng.choice([-1., 1.], size=actor.shape)
            tape = [9401, epoch, seed, int(i)]
            costs = []
            for sign in SIGNS:
                trial = (actor + EPS*np.asarray(sign)[:, None]*direction, memory)
                base, path = env.rollout(days[i], task, p, tape, table, trial, .2, trace=True)
                r, _ = classify(days[i], task, base, path, spec)
                costs.append(cost(r))
            actor = update(actor, origin, direction, costs)
            steps.append(dict(day=int(i), losses=costs))
    return dict(actor=actor.round(10).tolist(), steps=steps)


def restore(entry, seed, reference, warm):
    actor = reference[0] + .5*(warm[0] - reference[0])
    steps = entry["steps"]
    if len(steps) != len(rank.LEARN)*EPOCHS:
        raise ValueError("Incomplete policy search")
    for epoch in range(EPOCHS):
        rng = np.random.default_rng([9317, seed, epoch])
        for j, i in enumerate(rng.permutation(len(rank.LEARN))):
            direction = rng.choice([-1., 1.], size=actor.shape)
            row = steps[epoch*len(rank.LEARN)+j]
            if row["day"] != i or len(row["losses"]) != 4 or not np.isfinite(row["losses"]).all():
                raise ValueError("Bad counterfactual update")
            actor = update(actor, reference[0], direction, row["losses"])
    result = np.asarray(entry["actor"])
    if actor.shape != result.shape or not np.allclose(result, actor, rtol=0, atol=1e-9):
        raise ValueError("Changed scheduler")
    return result, warm[1]


def classifiers(directory, task, p):
    v = prev.data._read(directory / f"rank-{task}-{p}.json")
    if (v["source"] != prev.data.digest(rank.__file__) or v["task"] != task
            or v["profile"] != p or set(v["models"]) != set(rank.ARMS)):
        raise ValueError("Changed classifier")
    for x in v["models"].values():
        r = x["rule"]
        if r["threshold"] != min(item["cutoff"] for item in r["limits"].values()):
            raise ValueError("Inconsistent NP boundary")
        for limit in r["limits"].values():
            if rank.order_index(limit["n"]) != limit["index"]:
                raise ValueError("Wrong NP order statistic")
    return v["models"]


def train(folder, tasks):
    shared, tables, params, _ = prev.fitted(prev.ROOT)
    days = [rank.panel(d, shared) for d in rank.LEARN]
    stamp = prev.data.digest(__file__)
    for task, p in product(tasks, rank.PROFILES):
        path = folder / f"rank-{task}-{p}.json"
        spec = classifiers(folder, task, p)["np"]
        sha = prev.data.digest(path)
        for seed in SEEDS:
            old = params[task, p, seed]
            result = fit(days, task, p, seed, tables[task], spec, old["supervised"], old["robust"])
            restore(result, seed, old["supervised"], old["robust"])
            if stamp != prev.data.digest(__file__) or sha != prev.data.digest(path):
                raise ValueError("Policy or classifier changed during training")
            prev.write(folder / f"{task}-{p}-{seed}.json",
                       dict(source=stamp, classifier=sha, seed=seed, **result))
            print("Fitted", task, p, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--task", choices=rank.TASKS)
    args = parser.parse_args()
    train(args.weights, (args.task,) if args.task else rank.TASKS)
