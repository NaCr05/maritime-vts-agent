"""Frozen worker and manager training, followed by paired evaluation."""
from functools import lru_cache

from ..hybrid import experts, long, staged
from ..hybrid.horizon import build, joint
from ..hybrid.routing import ANCHOR, FQ, SL
from ..multitool.data import Fold
from . import manager

SEEDS = (0, 1, 2, 3, 4)
BUDGETS = (10, 12)
TRAIN_TAPE = 17
FAILURE = 0.2
TEST_TAPES = ((29, 0.2), (53, 0.2), (83, 0.2), (29, 0.0), (29, 0.4))
MASKS = ("order_only", "budget_only")
FLAT = ("fixed", ANCHOR, SL, FQ)
STAGED = {"staged_knn": ANCHOR, "staged_sl": SL, "staged_no_rl": "no_rl", "staged_hybrid": "hybrid"}
METHODS = (*FLAT, *STAGED, "manager_sl", *MASKS, "hrl")
STOCHASTIC = {"hrl", *MASKS, "manager_sl", "staged_hybrid"}


def _joint(pairs):
    return [joint(*pair, seed=TRAIN_TAPE, failure=FAILURE) for pair in pairs]


class _Gate:
    """Reuse exactly equal paid observations across repeated seed runs."""

    def __init__(self, gate):
        self.cached = lru_cache(maxsize=4096)(gate.select)

    def select(self, observation, pool):
        return self.cached(tuple(observation), pool)


def staged_baseline(data, seeds, episodes):
    # Refit last release's entire pipeline on all training cases. The Fold
    # object only needs a disjoint test field. fit_controller reads train only.
    train = tuple(c for pair in data["worker"] + data["manager"] for c in pair)
    fold = Fold(train, tuple(c for pair in data["validation"] for c in pair))
    result = []
    for kind in manager.TARGETS:
        models, gate = long.fit_controller(fold, kind, "repeat", 6, TRAIN_TAPE, FAILURE, seeds, episodes)
        result.append((models, _Gate(gate)))
        experts.transitions.cache_clear()
    return result


def _fit(cases, budget):
    policies = experts.fit(cases, budget, TRAIN_TAPE)
    experts.transitions.cache_clear()
    return policies


def train(data, budget, seeds=SEEDS, paths=4):
    """Non-hierarchical baselines get the full 720-ship training pool."""
    low, high = _joint(data["worker"]), _joint(data["manager"])
    flat = _fit(low + high, budget)
    workers = {"joint": _fit(low, budget)[SL]}
    for index, target in enumerate(manager.TARGETS):
        examples = [build(pair[index], "repeat", seed=TRAIN_TAPE, failure=FAILURE) for pair in data["worker"]]
        workers[target] = _fit(examples, 6)[SL]
    workers = {k: lru_cache(maxsize=8192)(f) for k, f in workers.items()}
    managers = [manager.fit(high, budget, workers, seed, paths) for seed in seeds]
    return flat, workers, managers


def _primitive(audit, budget, choose):
    state = audit.start(budget)
    indices = []
    while state.calls:
        i = choose(state)
        state = audit.step(state, i)
        indices.append(i)
    return state, [("primitive", budget, indices)]


def trials(audit, budget, models, previous, seeds):
    flat, workers, managers = models
    for name in FLAT:
        yield name, None, _primitive(audit, budget, flat[name])
    for name, expert in STAGED.items():
        for i in range(len(seeds) if name in STOCHASTIC else 1):
            policy = staged.Staged(previous, expert, i)
            outcome = _primitive(audit, budget, lambda state: policy.choose(state)[1])
            yield name, seeds[i] if name in STOCHASTIC else None, outcome
    for seed, (q, sl) in zip(seeds, managers, strict=True):
        for name, model in (("manager_sl", sl), ("hrl", q), ("order_only", q), ("budget_only", q)):
            restriction = name if name in MASKS else None
            yield name, seed, manager.play(audit, budget, workers, model, restriction)


def evaluate(pairs, split, budget, models, previous, seeds=SEEDS, tapes=TEST_TAPES):
    """One trace for a deterministic policy. Expand seeds only for paired statistics."""
    for tape, failure in tapes:
        for pair in pairs:
            audit = joint(*pair, seed=tape, failure=failure)
            for name, seed, (end, route) in trials(audit, budget, models, previous, seeds):
                yield dict(split=split, budget=budget, failure=failure, tape=tape,
                           vessel=str(pair[0].vessels[0]), policy=name, seed=seed,
                           certified=end.proof is not None, credits=budget - end.remaining,
                           calls=sum(len(step[2]) for step in route), decision=end.proof, route=route)
