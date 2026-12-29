"""Recurrent policy improvement and two matched learners on the same interventions."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from ..concurrent.env import queues
from ..credit.train import PROFILES, rank, score
from ..credit.world import ridge
from . import auction, baseline, data, gru

VALID_TAPES = (9301, 9323)
THRESHOLDS = (0., .03, .10, .25)
PROBABILITIES = (.02, .05, .15, .5)
EPOCHS = 10
HIDDEN = 16
MODES = ("exchange", "fixed_order", "myopic", "linear", "imitation")


def cohorts(folder, smoke):
    def read(day):
        records = data.load(day, folder / "cases")
        return queues(records[:300] if smoke else records)
    training = [read(d) for d in (data.TRAIN[:2] if smoke else data.TRAIN)]
    validation = [(read(d), tape) for d, tape in zip(data.VALID, VALID_TAPES, strict=True)]
    return training, validation


def offset(x):
    # Current savings start at the sum of the selected workers' bids.
    # Each 21-field offer ends in a grant-masked copy of its ten features.
    return x[:, -1, -21 * auction.WIDTH:].reshape(len(x), auction.WIDTH, 21)[:, :, 16].sum(axis=1)


def decide(prediction, auctions, mode, threshold):
    """Only strictly positive improvements defeat the no-purchase option."""
    if mode not in MODES or not np.isfinite(prediction).all():
        raise ValueError("Invalid prediction or mode")
    start = 0
    for actions in auctions:
        value, best = 0., ()
        for s in actions:
            scores = prediction[start]
            start += 1
            if mode == "fixed_order" and s != tuple(range(len(s))):
                continue
            if mode == "imitation":
                gain = scores[0] - threshold
            else:
                gain = scores[0] + (0. if mode == "myopic" else scores[1]) - threshold * len(s)
            if round(float(gain), 8) > value:
                best, value = s, round(float(gain), 8)
        yield best
    if start != len(prediction):
        raise ValueError("Extra predictions")


@dataclass(frozen=True)
class Models:
    sequence: gru.Model
    linear: np.ndarray
    imitation: gru.Model
    digest: str

    def predict(self, x, mode):
        if mode == "imitation":
            return self.imitation.predict(x)
        prediction = (x.reshape(len(x), -1) @ self.linear if mode == "linear"
                      else self.sequence.predict(x))
        prediction[:, 0] += offset(x)
        # After the public intake deadline no later cohort can be displaced.
        # This uses the schedule, never a lookup into the actual arrival list.
        prediction[x[:, -1, 1] == 0, 1] = 0.
        return prediction

    def policy(self, mode, threshold):
        return lambda x, auctions: decide(self.predict(x, mode), auctions, mode, threshold)


def learn(samples, seed, epochs):
    if not samples:
        raise ValueError("No feasible purchases")
    x = np.concatenate([s.x for s in samples])
    y = np.concatenate([s.returns for s in samples])
    y[:, 0] -= offset(x)
    # A supervised action classifier learns the winning set (no positive
    # labels if all sets lose). Both learners receive the same forks.
    best = np.concatenate([np.arange(len(s.x)) == s.best for s in samples])[:, None]
    seq = gru.fit(x, y, seed, epochs=epochs, hidden=HIDDEN)
    imit = gru.fit(x, best, seed, epochs=epochs, hidden=HIDDEN, binary=True)
    linear = np.round(ridge(x.reshape(len(x), -1), y), 10)
    linear.flags.writeable = False
    stamp = sha256((seq.digest + imit.digest).encode())
    stamp.update(np.asarray(linear, dtype="<f8").tobytes())
    return Models(seq, linear, imit, stamp.hexdigest())


@dataclass(frozen=True)
class Dispatcher:
    act: object
    models: Models
    thresholds: dict

    def policy(self, mode):
        return self.models.policy(mode, self.thresholds.get(mode, self.thresholds["exchange"]))


def fit(sample, task, seed, previous, *, smoke=False):
    training, valid = sample
    dispatch, stamps = {}, {}
    for profile in PROFILES:
        act = previous[1][profile].act
        trials = [trial for i, groups in enumerate(training)
                  for trial in auction.collect(groups, task, 8100 + seed + i, profile,
                                               act, 8200 + seed + i)]
        models = learn(trials, seed, 2 if smoke else EPOCHS)
        ref = score(valid, task, lambda g, t, f: baseline.previous.play(
            g, t, f, profile, "joint", previous))
        validation, prices = {}, {}
        for mode in ("exchange", "linear", "imitation"):
            history = []
            grid = PROBABILITIES if mode == "imitation" else THRESHOLDS
            for price in grid[:2] if smoke else grid:
                decide_fn = models.policy(mode, price)
                scores = score(valid, task, lambda g, t, f: auction.replay(
                    g, t, f, profile, act, decide_fn, auction.Counts()))
                history.append(dict(threshold=price, scores=scores))
            i = min(range(len(history)), key=lambda j: rank(history[j]["scores"], ref, task))
            validation[mode] = dict(selected=i, history=history)
            prices[mode] = history[i]["threshold"]
        dispatch[profile] = Dispatcher(act, models, prices)
        stamps[profile] = dict(**validation.pop("exchange"), validation=validation,
                               reference=ref, digest=models.digest, interventions=len(trials),
                               alternatives=sum(len(t.x) for t in trials),
                               contests=sum(t.contest for t in trials), best_swaps=sum(t.swap for t in trials),
                               later_changes=sum(int((t.returns[:, 1] != 0).sum()) for t in trials))
        print("Trained", task, seed, profile, len(trials), prices, flush=True)
    return dispatch, dict(task=task, seed=seed, profiles=stamps)


def diagnostics(samples, models):
    """Compare identical, unseen action sets after all blind paths have closed."""
    if not samples:
        return
    x = np.concatenate([s.x for s in samples])
    y = np.concatenate([s.returns for s in samples])
    for name in ("exchange", "linear"):
        error = models.predict(x, name) - y
        total = error[:, :2].sum(axis=1)
        # Resource targets were scaled by 0.1 in counterfactual().
        yield dict(model=name, auctions=len(samples), alternatives=len(x),
                   gain_mae=float(abs(total).mean()), gain_rmse=float(np.sqrt((total ** 2).mean())),
                   later_mae=float(abs(error[:, 1]).mean()),
                   resource_mae=float(abs(error[:, 2:]).mean() * 10))
