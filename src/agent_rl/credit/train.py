"""Policy improvement on paired interventions, then historical threshold selection."""
from dataclasses import dataclass
from itertools import chain

from ..concurrent import data as clock
from ..concurrent.env import queues
from ..cvar import control, data as tail
from ..world import data as load
from ..world.limits import LIMITS
from ..deadline import data as former
from . import baseline, queue, world

PROFILES = ("tight", "medium")
TRAIN = ("2026-03-11", "2026-04-18", "2026-05-04")
VALID = ("2026-05-09", "2026-05-16")
VALID_TAPES = (7109, 7117)
THRESHOLDS = (0., .02, .05, .10, .20)
SAMPLE = .65


@dataclass
class Model:
    act: object
    credit: world.Credit
    threshold: float


def cohorts(smoke):
    def panel(module, date):
        records = module.load(date)
        return queues(records[:240] if smoke else records)
    training = [panel(module, day) for module, day in zip((clock, clock, tail), TRAIN, strict=True)]
    valid = [(panel(module, day), tape) for module, day, tape in
             zip((load, former), VALID, VALID_TAPES, strict=True)]
    return training, valid


def rank(row, ref, task):
    """Keep the two resource means low while pursuing BOTH error rates."""
    limits = dict(fpr=min(ref["fpr"], LIMITS[task][0]), fnr=ref["fnr"],
                  queries=ref["queries"], delay=ref["delay"], cvar=ref["cvar"])
    gap = {k: max(0., row[k] - v) for k, v in limits.items()}
    violation = (gap["fnr"] + gap["fpr"] + .15 * gap["queries"]
                 + .005 * gap["delay"] + .05 * gap["cvar"])
    return violation > 0, violation, row["loss"] + row["fnr"] + row["fpr"]


def score(valid, task, play):
    return control.average([control.measure(play(groups, task, tape)) for groups, tape in valid])


def fit(sample, task, seed, previous, *, smoke=False):
    training, valid = sample
    models, stamps = {}, {}
    for profile in PROFILES:
        prior = previous[1][profile, "deadline"]
        act = queue.worker(prior.raw, prior.head.predict)
        trials = list(chain.from_iterable(
            queue.trials(groups, task, 6100 + seed + i, profile, act, 6300 + seed + i,
                         1. if smoke else SAMPLE)
            for i, groups in enumerate(training)))
        model = world.fit(trials)
        ref = score(valid, task, lambda g, t, f: baseline.play(g, t, f, profile, "deadline", previous))
        history = []
        for price in THRESHOLDS[:2] if smoke else THRESHOLDS:
            decide = model.policy("joint", price)
            scores = score(valid, task, lambda groups, t, f: (
                row for group in groups for row in queue.replay(group, t, f, profile, act, decide)))
            history.append(dict(threshold=price, scores=scores))
        index = min(range(len(history)), key=lambda i: rank(history[i]["scores"], ref, task))
        models[profile] = Model(act, model, history[index]["threshold"])
        stamps[profile] = dict(selected=index, reference=ref, history=history, digest=model.digest,
                               interventions=len(trials), peer_changes=sum(r.peers != 0 for r in trials),
                               later_changes=sum(r.later != 0 for r in trials))
    return models, dict(task=task, seed=seed, profiles=stamps)
