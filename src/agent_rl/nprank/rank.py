"""Fit two fixed-score models and choose inclusive NP cutoffs on held-out positives."""
import argparse
import math
from pathlib import Path

import numpy as np

from ..scheduling import benchmark as prev, env
from ..traffic import prior
from ..recurrent import encoder
from ..scheduling import data as history

TRAIN = prev.old.data.TRAIN
CAL = history.GATE[:4]
LEARN = history.GATE[4:] + history.DAYS[:3]
VALID = history.DAYS[3:]
TASKS, PROFILES = prev.t.TASKS, prev.t.PROFILES
ALPHA, DELTA = .10, .025
EPOCHS, PAIRS, TEMPERATURE, RANK_WEIGHT = 60, 32768, .4, .30
ARMS = ("ce", "np")


def panel(day, shared):
    if day in TRAIN:
        return prev.old.prepare([day], shared, prev.old.ROOT)[0]
    if day not in CAL + LEARN + VALID:
        raise ValueError("Not a development date")
    return prev.prepare(day, shared)


def features(group, path):
    """Use only causal terminal inputs, never outcomes, future polls or group flags.

    The prior's risk has already absorbed just the paid reports still valid at
    the stop time. No raw detail channel is read here.
    """
    day = group.day
    n = len(path.risk)
    age = path.stop
    i = np.arange(n)
    if np.any((age < 0) | (age > 5)):
        raise ValueError("Invalid decision time")
    trits = (day.observed // prior.KINDS) % 3
    past = age[:, None] - np.arange(6)
    signal = np.where(past >= 0, trits[i[:, None], np.maximum(0, past)], -1)
    p = path.risk.clip(1e-6, 1-1e-6)
    logit = np.log(p / (1-p))
    age_code = np.eye(6)[age]
    f = group.forecasts[i, age]
    clock = (day.arrival + age) * (2*np.pi / 144)
    x = np.column_stack((np.ones(n), logit, p, f, f**2, age_code,
                         np.sin(clock), np.cos(clock),
                         *(signal == v for v in (0, 1, 2)),
                         age_code * logit[:, None], f * logit[:, None]))
    return x


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60., 60.)))


def objective(scores, labels, positive, negative, weight):
    """BCE plus softplus on negative-minus-positive margins, including dL/ds."""
    n = len(labels)
    loss = np.mean(np.logaddexp(0., scores) - scores * labels)
    grad = (sigmoid(scores) - labels) / n
    if weight:
        margin = (scores[negative] - scores[positive]) / TEMPERATURE
        loss += weight * TEMPERATURE * np.logaddexp(0., margin).mean()
        g = weight * sigmoid(margin) / len(margin)
        grad += np.bincount(negative, g, minlength=n) - np.bincount(positive, g, minlength=n)
    return float(loss), grad


def fit(x, y, seed, weight):
    """Train an additive log-odds residual. Mine pairs outside the gradient."""
    if not (y.any() and (~y).any()) or len(x) != len(y):
        raise ValueError("Need both classes")
    rng = np.random.default_rng(seed)
    center, scale = x.mean(0), x.std(0).clip(.1)
    center[0], scale[0] = 0, 1
    design = (x - center) / scale
    w = np.zeros(x.shape[1])
    first, second = np.zeros_like(w), np.zeros_like(w)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    losses = []
    for epoch in range(1, EPOCHS+1):
        score = x[:, 1] + design @ w
        # Focus half the pairs near the lower positive decile, retaining
        # broad positive support. Use the same sampler in the CE control.
        ordered = pos[np.argsort(score[pos], kind="stable")]
        band = ordered[int(.05*len(pos)):max(1, int(.15*len(pos)))]
        a = np.r_[rng.choice(band, PAIRS//2), rng.choice(pos, PAIRS//2)]
        b = rng.choice(neg, PAIRS)
        value, g = objective(score, y, a, b, weight)
        losses.append(round(value, 10))
        grad = design.T @ g + .003*w
        first, second = .9*first + .1*grad, .99*second + .01*grad**2
        w -= .012 * first / (1-.9**epoch) / (np.sqrt(second/(1-.99**epoch)) + 1e-8)
    return dict(center=center.tolist(), scale=scale.tolist(), weights=w.tolist(), losses=losses)


def predict(x, model):
    score = x[:, 1] + ((x - model["center"]) / model["scale"]) @ model["weights"]
    return np.round(sigmoid(score), 10)


def order_index(n, alpha=ALPHA, delta=DELTA):
    """Largest 1-indexed k with Pr(Bin(n, alpha) < k) <= delta.

    Alert on score >= kth smallest positive score. A zero index means even
    the first order statistic has insufficient support, so alert on all.
    """
    if n < 1 or not (0 < alpha < 1 and 0 < delta < 1):
        raise ValueError("Invalid NP calibration")
    log_term = n * math.log1p(-alpha)
    total = 0.
    for k in range(n):
        total += math.exp(log_term)
        if total > delta:
            return k
        log_term += math.log((n-k)/(k+1)) + math.log(alpha/(1-alpha))
    return n


def calibrate(score, y, mask):
    if not np.all((score >= 0) & (score <= 1)):
        raise ValueError("Expected probabilities")
    limits = {}
    for key, group in (("new", mask), ("background", ~mask)):
        pos = np.sort(score[y & group])
        k = order_index(len(pos))
        limits[key] = dict(n=len(pos), index=k, cutoff=float(pos[k-1]) if k else 0.)
    cutoff = min(v["cutoff"] for v in limits.values())
    counts = prev.t.recall.fixed(score, y, mask, cutoff)
    return dict(limits=limits, threshold=cutoff, counts=counts)


def examples(groups, task, profile, table, ref, offset):
    x, y, masks = [], [], []
    for i, g in enumerate(groups):
        _, path = env.rollout(g, task, profile, offset+i, table, ref, .20, trace=True)
        x.append(features(g, path))
        y.append(g.day.labels[task])
        masks.append(g.day.scored)
    return np.concatenate(x), np.concatenate(y), np.concatenate(masks)


def train(output):
    stamp = history.digest(__file__)
    shared, tables, previous, _ = prev.fitted(prev.ROOT)
    training = [panel(d, shared) for d in TRAIN]
    calibration = [panel(d, shared) for d in CAL]
    output.mkdir(parents=True, exist_ok=True)
    for index, task in enumerate(TASKS):
        for j, p in enumerate(PROFILES):
            ref = previous[task, p, prev.t.SEEDS[0]]["supervised"]
            x, y, _ = examples(training, task, p, tables[task], ref, 8110)
            z, actual, mask = examples(calibration, task, p, tables[task], ref, 8120)
            models = {}
            for name, weight in zip(ARMS, (0., RANK_WEIGHT), strict=True):
                model = fit(x, y, 6310 + 2*index + j, weight)
                rule = calibrate(predict(z, model), actual, mask)
                models[name] = dict(model=model, rule=rule)
                print("Calibrated", task, p, name, rule, flush=True)
            if stamp != history.digest(__file__):
                raise ValueError("Changed classifier implementation")
            prev.write(output / f"rank-{task}-{p}.json",
                       dict(source=stamp, task=task, profile=p, models=models))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    train(parser.parse_args().output)
