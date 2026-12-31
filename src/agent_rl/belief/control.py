"""Paired full-episode policy search with common arrivals and failure draws."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from ..scheduling import metrics as rates
from ..traffic.train import SEEDS, TAPES
from . import fit, flow, model, split

EPOCHS, EPS, STEP = 2, .06, .035


def objective(row):
    """Use observed alarms only. A recall shortfall is priced for each population."""
    num, den = rates.fraction(row)
    v = rates.fields(num / den)
    loss = 0.
    for prefix in ("", "bg_"):
        miss = v["fixed_"+prefix+"fnr"]
        loss += (v["fixed_"+prefix+"fpr"] + 2*miss + 6*max(miss-.10, 0.)
                 + .12*v[prefix+"delay_seconds"]/3000.)
    return loss


def candidates(seed):
    for epoch in range(EPOCHS):
        rng = np.random.default_rng([seed, epoch, 63140])
        for i in rng.permutation(len(split.LEARN)):
            direction = rng.choice([-1., 1.], size=flow.INITIAL.shape)
            # No gradient for the constant offset in a fixed-size ranking.
            direction[0, 0] = 0
            yield int(i), [seed, epoch, int(i), 401], direction


def update(actor, direction, costs):
    """Symmetric perturbations against a mixture of mean and worst-mode loss."""
    values = np.asarray(costs, float)
    if values.shape != (2, 2) or not np.isfinite(values).all():
        raise ValueError("Missing episode costs")
    total = .5 * values.mean(1) + .5 * values.max(1)
    derivative = (total[1]-total[0]) / (2*EPS)
    return np.clip(actor - STEP * np.tanh(derivative/.08) * direction, -.5, .6)


def restore(seed, saved):
    actor = flow.INITIAL.copy()
    for (i, _, direction), row in zip(candidates(seed), saved["steps"], strict=True):
        if row["index"] != i:
            raise ValueError("Mismatched training day")
        actor = update(actor, direction, row["costs"])
    if not np.allclose(actor, saved["actor"], rtol=0, atol=1e-10):
        raise ValueError("Policy reconstruction failed")
    return np.asarray(saved["actor"])


def actors(learned):
    no_info = learned.copy()
    no_info[:, -1] = 0
    return dict(adaptive=flow.SUPERVISED, info=flow.INFO, belief=no_info, rl=learned)


def train(folder, tasks):
    shared, tables, laws, heads = fit.load(folder)
    panels = {(d,z): fit.panel(d,z,shared) for d,z in product(split.LEARN, fit.m.MODES)}
    stamp = fit.digest(__file__)
    for task,p in product(tasks, flow.PROFILES):
        checksum = fit.digest(folder / f"{task}-{p}.json")
        for seed in SEEDS:
            actor = flow.INITIAL.copy()
            steps = []
            for i, tape, direction in candidates(seed):
                costs = []
                for sign in (-1, 1):
                    trial = actor + sign*EPS*direction
                    values = []
                    for mode in fit.m.MODES:
                        panel = panels[split.LEARN[i], mode]
                        row, path = flow.rollout(panel, task, p, tape, tables[task], laws[task], trial)
                        predictions = model.classify(panel, task, path, heads[task,p], "rl")
                        value = flow.evaluate(panel.day, task, row, path, *predictions)
                        values.append(objective(value))
                    costs.append(values)
                actor = update(actor, direction, costs)
                steps.append(dict(index=i, costs=costs))
            saved = dict(seed=seed, classifier=checksum, source=stamp, steps=steps,
                         actor=actor.round(11).tolist())
            restore(seed, saved)
            if stamp != fit.digest(__file__) or checksum != fit.digest(folder / f"{task}-{p}.json"):
                raise ValueError("Model changed during learning")
            fit.write(folder / f"{task}-{p}-{seed}.json", saved)
            print("Trained", task, p, seed, len(steps), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--task", choices=fit.m.TASKS)
    args = parser.parse_args()
    train(args.weights, (args.task,) if args.task else fit.m.TASKS)
