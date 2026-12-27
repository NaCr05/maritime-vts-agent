"""Paired evaluation on disjoint vessels. References run only after policy decisions."""
from dataclasses import dataclass
import json

import numpy as np

from .data import LocalTools, components, split_tasks
from .env import SOURCES, Prices, acquire, catalog, initial
from .policies import Planners, graph, train_q
from .rollout import record, rollout

METRICS = ("coverage", "abstain", "unsupported", "calls", "credits", "return", "multi_tool")
COVER, CALLS, RETURN = (METRICS.index(x) for x in ("coverage", "calls", "return"))


def _score(trace):
    return np.array([
        trace.outcome == "certified", trace.decision == "abstain",
        trace.outcome in ("unsupported", "contradicted"), len(trace.calls), trace.credits,
        trace.reward, len({c.tool for c in trace.calls}) >= 2,
    ], dtype=float)


def references(case, budget, prices):
    """Uniform random policy and exact upper bounds with and without tool switches."""
    kind = case.question.kind
    calls = catalog(kind)
    cache = {}

    def rank(score):
        return score[RETURN], -score[CALLS]

    def visit(state):
        if state.mask in cache:
            return cache[state.mask]
        paid = budget - state.remaining
        ok = state.proof is not None
        distinct = {c.tool for i, c in enumerate(calls) if state.mask & (1 << i)}
        stop = np.array([ok, not ok, 0, state.mask.bit_count(), paid,
                         int(ok) - paid * prices.unit, len(distinct) >= 2], dtype=float)
        # A single tool may be called with different arguments, including
        # different vessels or sources. The cap applies to distinct names.
        single = stop if len(distinct) <= 1 else None
        if ok or not state.calls:
            result = (stop, stop, single)
        else:
            paths = [visit(acquire(case, state, call)) for call in state.calls]
            random = np.mean([r for r, _, _ in paths], axis=0)
            oracle = max([stop, *(o for _, o, _ in paths)], key=rank)
            if single is not None:
                single = max([stop, *(s for _, _, s in paths if s is not None)], key=rank)
            result = random, oracle, single
        cache[state.mask] = result
        return result

    return visit(initial(case.question, budget, prices))


@dataclass(frozen=True)
class Row:
    kind: str
    group: int
    scores: dict[str, np.ndarray]
    seed_hits: tuple[int, ...]


def select_k(training, kind, budget, prices):
    """Only outer-training vessels enter the three-way inner validation."""
    candidates = (10, 5, 20)  # prefer the prespecified 10 for exact ties
    methods = ("knn_static", "knn_replan", "supervised", "fitted_q")
    rewards = {m: {k: 0.0 for k in candidates} for m in methods}
    for fold in split_tasks(training, n_folds=3):
        groups = components(fold.train)
        train = [x for x in fold.train if x.question.kind == kind]
        test = [x for x in fold.test if x.question.kind == kind]
        for k in candidates:
            policies = Planners(train, budget, groups, prices=prices, k=k).policies()
            for name in methods:
                rewards[name][k] += sum(rollout(x, policies[name], budget, prices).reward for x in test)
    return {m: max(candidates, key=lambda k: round(rewards[m][k], 12)) for m in methods}


def fit_planners(training, kind, budget, prices, k):
    """Fit each controller on the entire training partition with its selected k."""
    selected = select_k(training, kind, budget, prices) if k is None else {}
    groups = components(training)
    train = [x for x in training if x.question.kind == kind]
    models = {neighbors: Planners(train, budget, groups, prices=prices, k=neighbors).policies()
              for neighbors in sorted(set(selected.values()) or {k})}
    base = next(iter(models.values()))
    return {m: models[selected[m]][m] if m in selected else p for m, p in base.items()}, selected


def evaluate(cases, split, budget, *, prices=Prices(), k=10, episodes=2000,
             seeds=(0, 1, 2, 3, 4), stream=None, report_seed=17, ais_query=None, choices=None):
    if episodes < 0 or (episodes and not seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Use non-negative episodes and distinct training seeds")
    graph("anomaly", budget, prices)  # validate before training
    folds = split_tasks(cases, split)
    groups = components([x for fold in folds for x in fold.test])
    rows = []
    for fold_id, fold in enumerate(folds):
        for kind in SOURCES:
            train = [x for x in fold.train if x.question.kind == kind]
            test = [x for x in fold.test if x.question.kind == kind]
            if not test:
                continue
            policies, selected = fit_planners(fold.train, kind, budget, prices, k)
            if choices is not None and selected:
                choices.append(dict(fold=fold_id, task=kind, **selected))
            methods = [(m, None, p) for m, p in policies.items()]
            if episodes:
                methods.extend(("q_learning", seed, train_q(train, budget, prices=prices,
                                                             episodes=episodes, seed=seed)) for seed in seeds)
            for case in test:
                scores, sampled = {}, []
                backend = LocalTools(ais_query, case) if ais_query is not None else case
                for name, seed, policy in methods:
                    trace = rollout(backend, policy, budget, prices)
                    if name == "q_learning":
                        sampled.append(_score(trace))
                    else:
                        scores[name] = _score(trace)
                    if stream is not None:
                        item = record(case, trace, budget, prices, report_seed, split=split,
                                      fold=fold_id, policy=name, seed=seed, k=selected.get(name, k))
                        stream.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
                if sampled:
                    scores["q_learning"] = np.mean(sampled, axis=0)
                scores["random"], scores["oracle"], scores["oracle_single"] = references(case, budget, prices)
                rows.append(Row(kind, groups[case.vessels[0]], scores, tuple(int(s[COVER]) for s in sampled)))
    return rows


def _round(value):
    return round(float(value), 6)


def _resample(rows, draws):
    """Columns are vessel components, including the two ships in each comparison."""
    labels, idx = np.unique([x.group for x in rows], return_inverse=True)
    weights = np.random.default_rng(20261227).multinomial(
        len(labels), np.full(len(labels), 1 / len(labels)), size=draws
    )
    one_hot = np.eye(len(labels))[idx]
    counts = weights @ one_hot.sum(axis=0)
    return lambda d: np.quantile((weights @ (one_hot.T @ d)) / counts, [0.025, 0.975])


def summarize(rows, draws=10000):
    """Average seeds within each case, then compare the same cases across methods."""
    summary, paired = [], []
    # These overlapping diagnostics are applied only to completed rollouts.
    # Policies never see whether a question actually needs more than one tool.
    slices = {
        "all": rows,
        "observed": [r for r in rows if r.kind != "conflict"],
        "requires_switch": [r for r in rows if r.scores["oracle"][COVER] > r.scores["oracle_single"][COVER]],
    }
    slices.update({task: [r for r in rows if r.kind == task] for task in SOURCES})
    for task, subset in slices.items():
        if not subset:
            continue
        series = {name: np.array([r.scores[name] for r in subset]) for name in subset[0].scores}
        common = dict(task=task, cases=len(subset), groups=len({r.group for r in subset}))
        for name, values in series.items():
            means = {key: _round(value) for key, value in zip(METRICS, values.mean(axis=0))}
            counts = ""
            if name == "q_learning":
                counts = " ".join(map(str, np.sum([r.seed_hits for r in subset], axis=0)))
            summary.append(dict(**common, policy=name, certified=_round(values[:, COVER].sum()),
                                **means, seed_counts=counts))
        interval = _resample(subset, draws)
        comparisons = [(rl, ref) for rl in ("fitted_q", "q_learning") if rl in series
                       for ref in ("supervised", "knn_replan")]
        comparisons.append(("knn_replan", "knn_static"))
        for method, baseline in comparisons:
            diff = series[method] - series[baseline]
            delta = diff[:, COVER]
            lo, hi = interval(delta)
            rlo, rhi = interval(diff[:, RETURN])
            paired.append(dict(**common, policy=method, baseline=baseline,
                               wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                               ties=int((delta == 0).sum()), delta_coverage=_round(delta.mean()),
                               coverage_lo=_round(lo), coverage_hi=_round(hi),
                               delta_return=_round(diff[:, RETURN].mean()),
                               return_lo=_round(rlo), return_hi=_round(rhi)))
    return summary, paired
