"""Paired recurrent policy gradients with mean or tail-weighted exploration."""
import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from ..recurrent import benchmark as old, controller as c, train as recurrent
from ..traffic import train as base
from . import env, recall

SEEDS, TAPES = old.SEEDS, old.TAPES
TASKS, PROFILES = old.TASKS, env.PROFILES
LEARNED = ("mean", "myopic", "robust")
POLICIES = ("greedy", "supervised", "transfer", *LEARNED, "safe")
REPLICAS = 3
EPOCHS = 3


def frozen(model):
    """Discard the alarm head. No policy parameter can change a score or cutoff."""
    actor, memory = model
    return actor[:2].copy(), memory.copy()


def calibrate(panels, task, profile, table, reference):
    # The scheduling actions are threshold-independent. Collect scores once.
    paths = [env.rollout(p, task, profile, tape, table, reference, .2, trace=True)[1]
             for p, tape in zip(panels, base.VALID_TAPES, strict=True)]
    risk = np.concatenate([p.risk for p in paths])
    y = np.concatenate([p.day.labels[task] for p in panels])
    mask = np.concatenate([p.day.scored for p in panels])
    cutoff = recall.at_recall(risk, y, mask, env.TARGET)["threshold"]
    # Quantize down so the calibration boundary remains inclusive across BLAS builds.
    cutoff = float(np.floor(cutoff * 1e8) / 1e8)
    return recall.fixed(risk, y, mask, cutoff)


def tail_weights(costs, robust):
    """Mix the average with the worst third. Share tail weight at ties."""
    v = np.asarray(costs, float)
    if v.shape != (REPLICAS,) or not np.isfinite(v).all():
        raise ValueError("Need three valid paired costs")
    extreme = v == v.max()
    return .5 / len(v) + .5 * extreme / extreme.sum() if robust else np.full(len(v), 1 / len(v))


def credit(path, panel, task, threshold):
    # Price a miss at the frozen decision boundary. The published ledger
    # retains the original prices. No reward enters the forward policy.
    price = np.clip((1 - threshold) / max(threshold, 1e-6), env.MISS, 20.)
    miss = panel.day.labels[task] & (path.risk < threshold)
    error = np.bincount((panel.day.arrival + path.stop)[miss], minlength=145)
    extra = (price - env.MISS) * error[env.CLOCK.start:env.CLOCK.stop]
    return replace(path, shaped=path.shaped - extra), path.charges.sum() + extra.sum()


def learn(training, task, profile, table, reference, threshold, seed, method):
    if method not in LEARNED or len(training) != 6:
        raise ValueError("Expected a supported method and six training days")
    actor = reference[0].copy()
    memory = c.initial(seed, (0, 0))[1]
    origin = [actor.copy(), memory.copy()]
    first, second = ([np.zeros_like(x) for x in origin] for _ in range(2))
    critic = np.zeros(c.DESK + c.HIDDEN)
    steps = []
    for epoch in range(EPOCHS):
        order = np.random.default_rng([seed, epoch]).permutation(len(training))
        for pair in order.reshape(-1, 2):
            paths, costs = [], []
            for replica in range(REPLICAS):
                cost = 0.
                for day in pair:
                    i = int(day)
                    tape = [3101, seed, epoch, i, replica]
                    rng = np.random.default_rng([4201, seed, epoch, i, replica])
                    _, path = env.rollout(training[i], task, profile, tape, table,
                                          (actor, memory), threshold, rng=rng)
                    item, total = credit(path, training[i], task, threshold)
                    paths.append(item)
                    cost += total
                costs.append(float(cost))
            weights = tail_weights(costs, method != "mean")
            advantage, critic = base.advantages(paths, critic, int(method != "myopic"))
            advantage *= np.repeat(weights * REPLICAS, 2)[:, None]
            grads = recurrent.gradient(paths, advantage, actor, memory)
            steps.append(dict(pair=pair.tolist(), costs=costs, weights=weights.tolist()))
            t = len(steps)
            for j, w in enumerate((actor, memory)):
                first[j] = .9 * first[j] + .1 * grads[j]
                second[j] = .99 * second[j] + .01 * grads[j] ** 2
                m = first[j] / (1 - .9 ** t)
                v = second[j] / (1 - .99 ** t)
                step = (.018, .008)[j] * m / (np.sqrt(v) + 1e-7)
                bound = (.2, .12)[j]
                w[:] = np.clip(w + step, origin[j] - bound, origin[j] + bound)
    return dict(steps=steps, actor=actor.round(10).tolist(), memory=memory.round(10).tolist(),
                critic=critic.round(10).tolist())


def snapshot():
    directory = Path(__file__).parent
    return {name: old.data.digest(directory / name) for name in ("env.py", "train.py", "recall.py")}


def fit(output, tasks=TASKS):
    snapshot_before = snapshot()
    shared, tables, previous = old.read_lock()
    training = old.prepare(old.data.TRAIN, shared, old.ROOT)
    valid = old.prepare(old.data.VALID, shared, old.ROOT)
    output.mkdir(exist_ok=True, parents=True)
    for task, p in product(tasks, PROFILES):
        reference = frozen(previous[task, p, SEEDS[0]]["rec_soft"])
        calibration = calibrate(valid, task, p, tables[task], reference)
        print("Calibrated", task, p, calibration, flush=True)
        for seed in SEEDS:
            entries = {m: learn(training, task, p, tables[task], reference,
                                calibration["threshold"], seed, m) for m in LEARNED}
            if snapshot_before != snapshot():
                raise ValueError("Changed training code")
            old.old.write(output / f"{task}-{p}-{seed}.json",
                          dict(task=task, profile=p, seed=seed, sources=snapshot_before,
                               calibration=calibration, models=entries))
            print("Fitted", task, p, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS)
    args = parser.parse_args()
    fit(args.output, (args.task,) if args.task else TASKS)
