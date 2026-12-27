"""Evaluate the previous four tasks with a learned, single-handoff controller."""
from dataclasses import asdict
from functools import partial

from ..multitool.benchmark import COVER, references
from ..multitool.data import LocalTools, components, split_tasks
from ..multitool.env import Prices, SOURCES, acquire, catalog, initial
from ..multitool.policies import Planners, features, train_q
from .routing import ANCHOR, FQ, Q, SL, Router, run


def observe(state):
    # Record the actual prefix even when two calls give identical counts.
    return features(state) + [float(bool(state.mask & (1 << i)))
                              for i in range(len(catalog(state.question.kind)))]


def fit(training, kind, budget, seeds, episodes):
    train = [x for x in training if x.question.kind == kind]
    experts = Planners(train, budget, components(training)).policies()
    return [{**experts, Q: train_q(train, budget, seed=s, episodes=episodes)} for s in seeds]


def fit_router(training, kind, budget, seeds, episodes):
    examples = []
    for inner in split_tasks(training, n_folds=3):
        models = fit(inner.train, kind, budget, seeds, episodes)
        for case in inner.test:
            if case.question.kind != kind:
                continue
            state = initial(case.question, budget, Prices())
            samples = [run(state, partial(acquire, case), model, observe, prefix=1, collect=True)
                       for model in models]
            if samples[0] is not None:
                returns = {m: sum(row[1][m] for row in samples) / len(samples)
                           for m in (ANCHOR, SL, FQ, Q)}
                examples.append((samples[0][0], returns))
    return Router(tuple(examples))


def play(backend, budget, model, name, gate):
    routing = name in ("hybrid", "no_rl")
    start = initial(backend.question, budget, Prices())
    trace, history = run(start, partial(acquire, backend), model, observe, name=name,
                         prefix=int(routing), router=gate if routing else None)
    trace["steps"] = [dict(expert=expert, call=asdict(action), remaining=state.remaining,
                           bounds=list(state.bounds)) for expert, action, state in history]
    return trace


def difficulty(case, budget):
    prices = Prices()
    start = initial(case.question, budget, prices)
    _, full, single = references(case, budget, prices)
    one = any(acquire(case, start, c).proof is not None for c in start.calls)
    return dict(feasible=bool(full[COVER]), single=bool(single[COVER]), one=one)


def evaluate(fold, budget, query, seeds, episodes):
    for kind in SOURCES:
        gate = fit_router(fold.train, kind, budget, seeds, episodes)
        models = fit(fold.train, kind, budget, seeds, episodes)
        for case in fold.test:
            if case.question.kind != kind:
                continue
            backend = LocalTools(query, case)
            traces = {}
            for name in ("fixed", ANCHOR, SL, FQ, Q, "no_rl", "hybrid"):
                selected = models if name in (Q, "hybrid") else models[:1]
                traces[name] = [play(backend, budget, model, name, gate) for model in selected]
            # Diagnostic labels never enter router training or policy calls.
            yield case, "short", difficulty(case, budget), traces
