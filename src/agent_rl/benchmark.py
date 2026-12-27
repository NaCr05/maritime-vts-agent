"""Matched-budget comparisons and vessel-clustered paired diagnostics."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations

import numpy as np

from .env import Case, WindowEnv
from .policies import QueryPolicies, by_order, train_q_learning
from .rollout import Trace, record, rollout


@dataclass
class Evaluation:
    case: Case
    required: int
    ambiguous: bool
    traces: dict[str, list[Trace]]
    controls: dict[str, list[bool]]


def _controls(case, policy, config):
    """Check the two counterfactuals for the same underlying question."""
    full = WindowEnv(case, **config, initial=range(len(case.sizes)))
    masked = WindowEnv(case, **config, blocked=range(1, len(case.sizes)))
    return rollout(full, policy).certified and rollout(masked, policy).outcome == "abstained"


def evaluate(folds, *, split, budget, cost=0.02, threshold=0.5, k=10,
             episodes=2000, seeds=(0, 1, 2, 3, 4), stream=None):
    """Fit inside each fold. Only diagnostic references see held-out outcomes."""
    config = dict(budget=budget, cost=cost, threshold=threshold)
    if episodes < 0 or (episodes and not seeds):
        raise ValueError("Use non-negative episodes with at least one training seed")
    rows = []
    orders = list(permutations(range(1, 5)))
    for fold in folds:
        selectors = QueryPolicies(fold.train, k=k, **config).policies()
        policies = [
            ("abstain", None, lambda _: "abstain"),
            ("always_no", None, lambda _: "no"),
            ("chronological", None, by_order(orders[0])),
            *((name, None, policy) for name, policy in selectors.items()),
        ]
        if episodes:
            policies.extend(("q_learning", seed, train_q_learning(
                fold.train, episodes=episodes, seed=seed, **config)) for seed in seeds)
        # Uniform random order, integrated exactly over all 4! permutations.
        policies.extend(("random_order", i, by_order(order)) for i, order in enumerate(orders))
        for case in fold.test:
            if len(case.sizes) != 5:
                raise ValueError("This benchmark requires five windows")
            traces, controls = defaultdict(list), defaultdict(list)
            for name, run, policy in policies:
                trace = rollout(WindowEnv(case, **config), policy)
                traces[name].append(trace)
                controls[name].append(_controls(case, policy, config))
                if stream is not None:
                    record(stream, case, trace, split=split, method=name, run=run, config=config)
            start = WindowEnv(case, **config).reset()
            rows.append(Evaluation(case, start.required, start.proof is None, traces, controls))

    # Hindsight references are constructed after all predictions are fixed.
    # Prefer higher coverage, then fewer calls, then lexicographic order.
    def fixed_score(i):
        series = [row.traces["random_order"][i] for row in rows]
        return sum(t.certified for t in series), -sum(len(t.queries) for t in series)

    if not rows:
        raise ValueError("No test cases")
    best = max(range(len(orders)), key=fixed_score)
    for row in rows:
        trials = row.traces["random_order"]
        row.traces["hindsight_fixed"] = [trials[best]]
        # A clairvoyant agent can abstain immediately on an impossible case.
        row.traces["oracle"] = [max([*trials, *row.traces["abstain"]], key=lambda t: t.reward)]
    return rows


def _cluster_weights(rows, draws=10000):
    """Resample vessels, keeping every month and every method paired."""
    vessels, index = np.unique([row.case.vessel for row in rows], return_inverse=True)
    rng = np.random.default_rng(20261227)
    counts = rng.multinomial(len(vessels), np.full(len(vessels), 1 / len(vessels)), size=draws)
    weights = counts[:, index]
    return weights / weights.sum(axis=1, keepdims=True)


def summarize(rows):
    """One observation per case. Average over seeds or permutations first."""
    def coverage(name):
        return np.array([[t.certified for t in row.traces[name]] for row in rows], dtype=float)

    weights = _cluster_weights(rows)
    reference = coverage("chronological").ravel()
    possible = coverage("oracle").ravel().astype(bool)
    positive = np.array([sum(row.case.low) >= row.required for row in rows])
    matched = possible & np.array([row.ambiguous for row in rows])
    summary = []
    for name in rows[0].traces:
        scores = coverage(name)
        by_case = scores.mean(axis=1)
        trials = [t for row in rows for t in row.traces[name]]
        diff = by_case - reference
        low, high = np.quantile(weights @ diff, (0.025, 0.975))
        controls = [row.controls[name] for row in rows] if name in rows[0].controls else None
        triple = ""
        if controls is not None and matched.any():
            triple = (scores * np.array(controls))[matched].mean()
        summary.append(dict(
            policy=name, cases=len(rows), certified=by_case.sum(), coverage=by_case.mean(),
            mean_queries=np.mean([len(t.queries) for t in trials]),
            mean_return=np.mean([t.reward for t in trials]),
            abstain=np.mean([t.decision == "abstain" for t in trials]),
            unsupported=np.mean([t.outcome in ("contradicted", "unsupported") for t in trials]),
            positive_coverage=by_case[positive].mean() if positive.any() else "",
            negative_coverage=by_case[~positive].mean() if (~positive).any() else "",
            certifiable=int(possible.sum()), triples=int(matched.sum()), triple_success=triple,
            delta_vs_order=diff.mean(), ci_low=low, ci_high=high,
            seed_counts=" ".join(str(int(x)) for x in scores.sum(axis=0)) if name == "q_learning" else "",
        ))
    return summary
