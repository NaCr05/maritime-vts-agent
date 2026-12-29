"""Fit primal policies, update dual prices and select under a matched FNR guard."""
from dataclasses import asdict, dataclass

from ..concurrent.env import BUCKETS, queues, replay as legacy
from ..world.control import PROFILES, worker
from ..world.limits import LIMITS
from ..world.sim import replay
from . import objective, returns

VARIANTS = ("mean_rl", "no_guard", "task_cvar")
STEPS = 8
CALIBRATION = ("2026-02-08", "2026-03-24", "2026-04-07")
CAL_TAPES = (4103, 4111, 4127)


@dataclass
class Policy:
    act: object
    plans: dict
    digest: str
    raw: object
    tables: dict
    correction: dict


def measure(rows):
    pos = fp = fn = queries = ticks = 0
    losses = []
    for row in rows:
        y = row["target"]
        pos += y
        fp += int(not y and row["alert"])
        fn += int(y and not row["alert"])
        ticks += row["tick"]
        queries += row["queries"]
        losses.append(row["loss"])
    n = len(losses)
    if not 0 < pos < n:
        raise ValueError("Need both classes in calibration")
    eta, tail = objective.empirical_tail(losses)
    return dict(loss=round(sum(losses), 6) / n, eta=eta, cvar=round(tail, 10),
                fnr=fn / pos, fpr=fp / (n - pos), delay=10 * ticks / n, queries=queries / n)


def average(rows):
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}


def reference(valid, task, prior):
    worker, plans, _ = prior
    targets = {}
    for profile in PROFILES:
        scores = []
        for groups, tape in valid:
            scores.append(measure(row for g in groups for row in
                                  legacy(g, task, tape, profile, "residual", worker, plans[profile])))
        targets[profile] = average(scores)
    return targets


def evaluate(valid, task, profile, policy, ref):
    scores = []
    for groups, tape in valid:
        scores.append(measure(row for group in groups for row in
                              replay(group, task, tape, profile, policy.act, policy.plans[profile])))
    return dict(**average(scores), ref_cvar=ref["cvar"], ref_fnr=ref["fnr"])


def rank(row, task, variant):
    """FNR eligibility precedes normalized constraint violations and utility."""
    fpr, delay, query = LIMITS[task]
    failed = variant != "no_guard" and row["fnr"] > row["ref_fnr"]
    ratios = [row["fpr"] / fpr, row["delay"] / delay, row["queries"] / query]
    if variant != "mean_rl":
        ratios.append(row["cvar"] / row["ref_cvar"])
    excess = sum(max(0., r - 1) for r in ratios)
    score = row["loss"] + .5 * row["fnr"] + .003 * row["delay"]
    return failed, excess, score


def candidate(tables, prior, correction, groups, task, seed):
    raw = worker(tables, prior)
    act = returns.adjust(raw, correction) if correction else raw
    model = returns.dynamics(groups, act, task, seed)
    plans = {p: returns.plan(model, BUCKETS[p]) for p in PROFILES}
    signature = returns.fingerprint(tables, correction, model, plans.values())
    return Policy(act, plans, signature, raw, tables, correction)


def fit(train, training, calibration, prior, task, seed, steps=STEPS):
    """Each variant trains independently, with the same three calibration days."""
    valid = [(queues(rows), t) for rows, t in zip(calibration, CAL_TAPES, strict=True)]
    ref = reference(valid, task, prior)
    groups = queues(training)
    traces = list(returns.tapes(training, task, seed))
    solver = objective.TailQ(train, task, seed)
    policies, histories = {}, {}
    first = None
    for variant in VARIANTS:
        p = objective.initial(variant)
        history, best = [], {}
        for step in range(steps):
            # Full and no-guard start from the same policy before the first update.
            if step == 0 and first is not None and variant == "task_cvar":
                model, reports = first
            else:
                tables = solver.solve(p)
                correction = returns.fit_returns(traces, worker(tables, prior[0]), task, p)
                model = candidate(tables, prior[0], correction, groups, task, seed)
                reports = {k: evaluate(valid, task, k, model, ref[k]) for k in PROFILES}
                if step == 0 and variant == "no_guard":
                    first = model, reports
            for k in PROFILES:
                key = rank(reports[k], task, variant)
                if k not in best or key < best[k][0]:
                    best[k] = key, step, model
            history.append(dict(prices=asdict(p), digest=model.digest, scores=reports))
            p = objective.update(p, list(reports.values()), task, variant, step)
        histories[variant] = dict(rounds=history, selected={k: v[1] for k, v in best.items()},
                                  fallback={k: v[0][0] for k, v in best.items()})
        for profile, (key, _, choice) in best.items():
            # No guard-eligible iterate on development: execute the frozen residual.
            policies[profile, variant] = None if key[0] else choice

    controls = {}
    for profile in PROFILES:
        chosen = policies[profile, "task_cvar"]
        policies[profile, "myopic"] = chosen
        raw = (candidate(chosen.tables, prior[0], {}, groups, task, seed)
               if chosen is not None else None)
        policies[profile, "load_only"] = raw
        controls[profile] = raw.digest if raw is not None else None
    stamp = dict(task=task, seed=seed, fits=histories, load_only=controls)
    return policies, stamp
