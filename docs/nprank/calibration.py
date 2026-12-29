"""Independent deterministic replay for supervised calibration checks only."""
from types import SimpleNamespace

import numpy as np

from src.agent_rl.nprank import rank
from src.agent_rl.scheduling import env
from src.agent_rl.traffic import policy


def top(scores, limit):
    """Preserve admission order at a service boundary tied to floating precision."""
    if limit == 0:
        return np.empty(0, dtype=int)
    if not 0 < limit <= len(scores):
        raise ValueError("Invalid service limit")
    cut = np.partition(scores, -limit)[-limit]
    certain = np.flatnonzero(scores > cut + 1e-12)
    tied = np.flatnonzero((scores >= cut - 1e-12) & (scores <= cut + 1e-12))
    return np.r_[certain, tied[:limit-len(certain)]]


def trace(group, task, profile, table, ref, tape):
    """Replay the memory-independent reference without BLAS row-dependent tie breaks."""
    actor = ref[0]
    if np.any(actor[:, env.c.LOCAL:]):
        raise ValueError("Expected the supervised policy")
    day = group.day
    n = len(day.arrival)
    fault = np.random.default_rng(tape).random((n, 6)) < .15
    calls, evidence = np.zeros((2, n), dtype=int)
    stop = np.full(n, -1, dtype=int)
    risk = np.full(n, np.nan)
    live = np.empty(0, dtype=int)
    load, grants, seen = 0., 0, 0
    for now in env.CLOCK:
        arrivals = day.batches[now]
        seen += len(arrivals)
        live = np.r_[live, arrivals]
        if not len(live):
            load *= .85
            continue
        k = seen // env.PROFILES[profile] - grants
        cap = env.CAPACITY - int(48*load)
        age = now - day.arrival[live]
        plain = day.observed[live, age]
        f = group.forecasts[live, age]

        def view_and_score(action):
            estimates = env.c.prefix(table, plain, evidence[live], f, task)
            v = policy.View(estimates, age, evidence[live], calls[live], cap, load, k, now)
            x = np.column_stack((policy.features(v), f))
            return estimates, np.sum(x * actor[action, :env.c.LOCAL], axis=1)

        pre, q = view_and_score(0)
        eligible = np.flatnonzero(calls[live] < 2)
        buy = eligible[top((pre[:, 3] + q)[eligible], k)]
        grants += k
        calls[live[buy]] += 1
        ok = buy[~fault[live[buy], age[buy]]]
        detail = day.detail[live[ok], age[ok]]
        evidence[live[ok]] = detail
        post, w = view_and_score(1)
        p, cont = post[:, :2].T
        margin = np.minimum(env.MISS*p, 1-p) - cont
        price = (.04 * min(cap, int((margin > 0).sum())) / env.CAPACITY
                 + .015 * load - .003 + .01 * group.pressure[now])
        requests = np.flatnonzero(((margin - price) / .07 + w > 0) & (age < 5))
        keep = np.zeros(len(live), dtype=bool)
        keep[requests[top(margin[requests], min(cap, len(requests)))]] = True
        stop[live[~keep]] = age[~keep]
        risk[live[~keep]] = p[~keep]
        evidence[live] = 0
        evidence[live[ok]] = env.DETAILS + detail
        live = live[keep]
        load = .85*load + .15*len(live)/env.CAPACITY
    assert grants == n // env.PROFILES[profile] and not len(live)
    assert np.all((stop >= 0) & (stop <= 5)) and np.isfinite(risk).all()
    return SimpleNamespace(stop=stop, risk=risk)


def examples(days, task, profile, table, ref):
    x, y, masks = [], [], []
    for i, group in enumerate(days):
        path = trace(group, task, profile, table, ref, 8120+i)
        x.append(rank.features(group, path))
        y.append(group.day.labels[task])
        masks.append(group.day.scored)
    return np.concatenate(x), np.concatenate(y), np.concatenate(masks)
