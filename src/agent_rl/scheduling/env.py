"""Run the full desk clock with a fixed risk model and two trainable actions."""
from dataclasses import dataclass

import numpy as np

from ..traffic import policy
from ..traffic.env import CAPACITY, CLOCK, PROFILES, Trajectory, resources
from ..traffic.prior import DETAILS, MISS, POS_WAIT, QUERY, WAIT
from ..recurrent import controller as c
from .recall import at_recall

TARGET = .90


def wait(view, x, actor, pressure, rng):
    """Only request a slot. Rank over-capacity requests by the shared prior."""
    p, cont = view.estimates[:, :2].T
    stop = np.minimum(MISS * p, 1 - p)
    price = (.04 * min(view.cap, int((stop > cont).sum())) / CAPACITY
             + .015 * view.load - .003 + .01 * pressure)
    logit = (stop - cont - price) / .07 + x @ actor[1]
    grad = np.zeros(c.WIDTH)
    if rng is None:
        request = (logit > 0) & (view.age < 5)
    else:
        prob = np.where(view.age < 5, 1 / (1 + np.exp(-logit)), 0.)
        request = rng.random(len(p)) < prob
        grad = (request - prob) @ x
    ids = np.flatnonzero(request)
    if len(ids) > view.cap:
        request[ids[np.argsort((cont - stop)[ids], kind="stable")[view.cap:]]] = False
    return request, grad, len(ids) - int(request.sum())


@dataclass
class Path(Trajectory):
    inputs: np.ndarray
    risk: np.ndarray
    stop: np.ndarray


def rollout(panel, task, profile, tape, table, model, threshold, *, rng=None, trace=False,
            greedy=False):
    """Record decisions first. Settle labels only after every ship has left.

    charges uses the true settlement clock. For offline updates we attribute
    terminal costs back to the locked decision and telescope the prefix priors.
    """
    day = panel.day
    weights, memory = model
    hidden = np.zeros(c.HIDDEN)
    n = len(day.arrival)
    period = PROFILES[profile]
    if table.shape[1] != 5 or weights.shape != (2, c.WIDTH) or not 0 <= threshold <= 1:
        raise ValueError("Wrong model dimensions")
    # Relative-age fault draw independent of which other ships buy.
    faults = np.random.default_rng(tape).random((n, 6)) < .15
    calls, decision, evidence = np.zeros((3, n), dtype=int)
    alert = np.zeros(n, dtype=bool)
    risk = np.full(n, np.nan)
    current = np.empty(0, dtype=int)
    issued = seen = failed = active = denied = 0
    load = congestion = idle = 0.
    charges = np.zeros(145)
    record = rng is not None or trace
    if record:
        shaped = np.zeros(145)
        scores = np.zeros((145, 2, c.WIDTH))
        states = np.zeros((145, c.DESK + c.HIDDEN))
        inputs = np.zeros_like(states)
        ledger = []
    for now in CLOCK:
        new = day.batches[now]
        seen += len(new)
        grants = seen // period - issued
        issued += grants
        current = np.concatenate((current, new))
        if not len(current):
            load *= .85
            continue
        age = now - day.arrival[current]
        capacity = CAPACITY - int(48 * load)
        key = day.observed[current, age]
        f = panel.forecasts[current, age]
        pressure = panel.pressure[now]
        before = c.prefix(table, key, evidence[current], f, task)
        view = policy.View(before, age, evidence[current], calls[current], capacity, load, grants, now)
        obs = c.state(view, f, pressure)
        hx = np.concatenate((obs, hidden))
        hidden = np.tanh(hx @ memory)
        if greedy:
            if rng is not None:
                raise ValueError("Only learned heads can sample")
            buy, _ = policy.allocate(view, policy.BASE, greedy=True)
            q_score = np.zeros(c.WIDTH)
        else:
            buy, q_score = c.allocate(view, c.features(view, f, hidden), weights, rng)
        if len(buy) != grants or len(np.unique(buy)) != grants or (
                grants and (buy.min() < 0 or buy.max() >= len(current) or (view.calls[buy] >= 2).any())):
            raise ValueError("Illegal service assignment")
        if grants and (view.calls < 2).sum() > grants:
            active += grants
        recipients = current[buy]
        good = ~faults[recipients, age[buy]]
        failed += grants - int(good.sum())
        calls[recipients] += 1
        delivered = buy[good]
        evidence[current[delivered]] = day.detail[current[delivered], age[delivered]]
        updated = c.prefix(table, key, evidence[current], f, task) if len(delivered) else before
        after = policy.View(updated, age, evidence[current], calls[current],
                            capacity, load, grants, now)
        keep, grad, blocked = wait(after, c.features(after, f, hidden), weights, pressure, rng)
        risk[current[~keep]] = updated[~keep, 0]
        alarms = (updated[:, 0] >= threshold) & ~keep
        denied += blocked
        waiting = int(keep.sum())
        if (keep & (age >= 5)).any() or (alarms & keep).any():
            raise ValueError("Invalid deadline or simultaneous actions")
        extra, unused, next_load = resources(load, waiting, min(int((age < 5).sum()), capacity))
        congestion += extra
        idle += unused
        charges[now] = QUERY * grants + WAIT * waiting + extra + unused
        decision[current[~keep]] = now
        alert[current] = alarms
        survivors = current[keep]
        evidence[current] = 0
        fresh = current[delivered]
        evidence[fresh] = DETAILS + after.evidence[delivered]
        if record:
            states[now] = np.concatenate((obs, hidden))
            inputs[now] = hx
            scores[now, 0], scores[now, 1] = q_score, grad
            shaped[now] += before[:, 2].sum() - charges[now]
            # Subtract the next-prior term from the preceding decision.
            # New arrivals are exogenous, so only carried vessels telescope.
            shaped[now - 1] -= before[:len(current) - len(new), 2].sum()
            if trace:
                ledger.append((now, grants, tuple(recipients.tolist()), tuple(survivors.tolist()),
                               tuple(current[alarms].tolist()), capacity))
        current, load = survivors, next_load
    ticks = decision - day.arrival
    if (len(current) or (ticks < 0).any() or (ticks > 5).any() or (calls > 2).any()
            or int(calls.sum()) != issued or issued != n // period):
        raise ValueError("Unbalanced or incomplete schedule")

    if not np.all((risk >= 0) & (risk <= 1)) or not np.array_equal(alert, risk >= threshold):
        raise ValueError("Incomplete or altered classifier decision")
    y = day.labels[task]
    miss, false = y & ~alert, ~y & alert
    terminal = MISS * miss + false + POS_WAIT * ticks * y
    charges += np.bincount(day.arrival + 7, weights=terminal, minlength=145)
    mask = day.scored
    row = dict(n=int(mask.sum()), positive=int(y[mask].sum()), miss=int(miss[mask].sum()),
               false_alarm=int(false[mask].sum()), ticks=int(ticks[mask].sum()), full_n=n,
               full_positive=int(y.sum()), full_miss=int(miss.sum()), full_false_alarm=int(false.sum()),
               full_ticks=int(ticks.sum()), full_positive_ticks=int(ticks[y].sum()),
               queries=issued, quota=n // period, failures=failed, active=active,
               scored_queries=int(calls[mask].sum()), loss=round(float(charges.sum()), 9),
               congestion=round(congestion, 9), idle=round(idle, 9), denied=denied)
    if rng is None:
        # The daily ROC comparison is ex post. Never use its operating point to act.
        matched = at_recall(risk, y, mask, TARGET)
        row.update({"roc_" + k: v for k, v in matched.items()})
    if not record:
        return row
    shaped -= np.bincount(decision, weights=terminal, minlength=145)
    potential = c.prefix(table, day.observed[:, 0], np.zeros(n, int), panel.forecasts[:, 0], task)[:, 2]
    if not np.isclose(shaped.sum(), potential.sum() - charges.sum(), rtol=1e-10, atol=1e-8):
        raise ValueError("Trajectory credit did not conserve the day return")
    sl = slice(CLOCK.start, CLOCK.stop)
    return row, Path(scores[sl], states[sl], shaped[sl], charges, ledger, inputs[sl], risk, ticks)
