"""One UTC day per episode. Full traffic competes for service and watch slots."""
from dataclasses import dataclass

import numpy as np

from . import policy
from .prior import DETAILS, MISS, POS_WAIT, QUERY, WAIT

PROFILES = {"tight": 12, "medium": 6}
CLOCK = range(7, 143)
CAPACITY = 144


@dataclass
class Trajectory:
    scores: np.ndarray
    states: np.ndarray
    shaped: np.ndarray
    charges: np.ndarray
    ledger: list


def resources(load, waiting, feasible):
    """Charge congestion, idle usable slots and update fatigue for later ticks."""
    if not 0 <= waiting <= feasible:
        raise ValueError("Overbooked watch")
    congestion = .02 * waiting ** 2 / CAPACITY + .015 * load * waiting
    idle = .003 * (feasible - waiting)
    return congestion, idle, .85 * load + .15 * waiting / CAPACITY


def rollout(day, task, profile, tape, table, weights=policy.BASE, *, greedy=False,
            rng=None, trace=False):
    """Record decisions first. Settle labels only after every ship has left.

    charges uses the true settlement clock. For offline updates we attribute
    terminal costs back to the locked decision and telescope the prefix priors.
    """
    n = len(day.arrival)
    period = PROFILES[profile]
    if table.shape[1] != 5 or weights.shape != policy.SHAPE:
        raise ValueError("Wrong model dimensions")
    # Relative-age fault draw independent of which other ships buy.
    faults = np.random.default_rng(tape).random((n, 6)) < .15
    calls, decision, evidence = np.zeros((3, n), dtype=int)
    alert = np.zeros(n, dtype=bool)
    current = np.empty(0, dtype=int)
    issued = seen = failed = active = denied = 0
    load = congestion = idle = 0.
    charges = np.zeros(145)
    record = rng is not None or trace
    if record:
        shaped = np.zeros(145)
        scores = np.zeros((145, *policy.SHAPE))
        states = np.zeros((145, 15))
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
        before = table[key + evidence[current]]
        view = policy.View(before, age, evidence[current], calls[current], capacity, load, grants, now)
        buy, q_score = policy.allocate(view, weights, greedy, rng)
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
        after = policy.View(table[key + evidence[current]], age, evidence[current], calls[current],
                            capacity, load, grants, now)
        keep, alarms, grad, blocked = policy.decide(after, weights, greedy, rng)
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
            states[now] = policy.critic_state(view)
            scores[now, 0], scores[now, 1:] = q_score, grad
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
    if not record:
        return row
    shaped -= np.bincount(decision, weights=terminal, minlength=145)
    potential = table[day.observed[:, 0], 2]
    if not np.isclose(shaped.sum(), potential.sum() - charges.sum(), rtol=1e-10, atol=1e-8):
        raise ValueError("Trajectory credit did not conserve the day return")
    sl = slice(CLOCK.start, CLOCK.stop)
    return row, Trajectory(scores[sl], states[sl], shaped[sl], charges, ledger)
