"""Held-out repeated events, joint investigations and a full-count control."""
from ..multitool.data import split_tasks
from .experts import blocks, fit, observe
from .horizon import build, joint
from .routing import ANCHOR, FQ, Q, SL, Router, run
from .tabular import train

BUDGETS = {"repeat": (6, 8), "count": (6, 8), "joint": (10, 12)}


def audits(cases, kind, goal, seed, failure):
    voyages = {(x.vessels, x.month): x for x in cases if x.question.kind == "voyage"}
    for case in cases:
        if case.question.kind != ("anomaly" if kind == "joint" else kind):
            continue
        if goal == "joint":
            audit = joint(case, voyages[case.vessels, case.month], seed=seed, failure=failure)
        else:
            audit = build(case, goal, seed=seed, failure=failure)
        yield case, audit


def fit_controller(fold, kind, goal, budget, seed, failure, seeds, episodes):
    def train_models(cases):
        data = [a for _, a in audits(cases, kind, goal, seed, failure)]
        # Only the failure tape varies with the scenario seed.
        models = fit(data, budget, 17)
        learners = [train(data, budget, seed=s, episodes=episodes) for s in seeds]
        return models, learners

    examples = []
    for inner in split_tasks(fold.train, n_folds=3):
        models, learners = train_models(inner.train)
        experts = {k: models[k] for k in (ANCHOR, SL, FQ)}
        experts.update(enumerate(learners))
        for _, a in audits(inner.test, kind, goal, seed, failure):
            row = run(a.start(budget), a.step, experts, observe, prefix=2, collect=True)
            if row is not None:
                row[1][Q] = sum(row[1].pop(i) for i in range(len(seeds))) / len(seeds)
                examples.append(row)
    models, learners = train_models(fold.train)
    return [{**models, Q: q} for q in learners], Router(tuple(examples))


def evidence(before, index, after, expert):
    chosen, result = before.cells[index], after.cells[index]
    step = dict(expert=expert, part=index + 1, tool=chosen.stage, price=chosen.price,
                left=result.left, right=result.right, hit=result.hit,
                failed=result.stage == "backup", bounds=list(after.bounds), remaining=after.remaining)
    if before.kind == "joint":
        step["blocks"] = blocks(after)
    return step


def play(audit, budget, models, gate, name):
    routing = name in ("hybrid", "no_rl")
    start = audit.start(budget)
    trace, history = run(start, audit.step, models, observe, name=name,
                         prefix=2 if routing else 0, router=gate if routing else None)
    trace["steps"] = []
    state = start
    for expert, i, after in history:
        trace["steps"].append(evidence(state, i, after, expert))
        state = after
    return trace


def evaluate(fold, kind, goal, budget, seed, failure, seeds, episodes):
    models, gate = fit_controller(fold, kind, goal, budget, seed, failure, seeds, episodes)
    for case, audit in audits(fold.test, kind, goal, seed, failure):
        traces = {}
        for name in (*models[0], "no_rl", "hybrid"):
            selected = models if name in (Q, "hybrid") else models[:1]
            traces[name] = [play(audit, budget, model, gate, name) for model in selected]
        minimum = audit.minimum(audit.start(budget))
        diagnostics = dict(feasible=minimum <= budget, min_credits=minimum, min_calls=audit.min_calls)
        yield case, goal, diagnostics, traces
