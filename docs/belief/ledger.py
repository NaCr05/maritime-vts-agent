"""Reconcile service, evidence and posterior paths from the recorded transactions."""
from math import isclose

import numpy as np

from src.agent_rl.traffic.env import CAPACITY, CLOCK, PROFILES
from src.agent_rl.traffic.prior import DETAILS, KINDS


def _logit(p):
    p = np.clip(p, 1e-6, 1-1e-6)
    return np.log(p) - np.log1p(-p)


def _prob(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


def _rank(ship, age, tick, valid, priorities, capacity):
    """Select winners within each tick, preserving arrival and row order on ties."""
    eligible = np.flatnonzero(valid)
    order = np.lexsort((ship[eligible], -age[eligible], -priorities[eligible].round(10),
                        tick[eligible]))
    ranked = eligible[order]
    times = tick[ranked]
    counts = np.bincount(times, minlength=144)
    first = counts.cumsum() - counts
    return ranked[np.arange(len(times)) - first[times] < capacity[times]]


def _adjustment(weights, belief, age, calls, load, pressure, gain):
    p = np.clip(belief, 1e-12, 1-1e-12)
    h = -(p*np.log(p) + (1-p)*np.log1p(-p))
    terms = [np.full_like(h, weights[0]), h*weights[1], belief*weights[2], age/5*weights[3],
             belief*(1-belief)*4*weights[4], calls/2*weights[5], h*load*weights[6],
             pressure*h*weights[7], np.minimum(3., gain*20)*weights[8]]
    return np.column_stack(terms).sum(1)


def check(panel, task, profile, tape, table, law, row, path, *, actor=None):
    """Audit one traced episode without replaying the environment.

    The optional actor also checks the full query order, watch projection
    and exact denial count. Neither audit needs outcomes or unpaid messages.
    """
    d = panel.day
    n = len(d.arrival)
    assert path.ledger and n == row["full_n"] and d.scored.sum() == row["n"]
    assert all(v.shape == (n,) for v in (path.risk, path.belief, path.information, path.stop, path.replies))
    times, funded, bought, retained, capacities = zip(*path.ledger, strict=True)
    times = np.asarray(times)
    assert times.dtype.kind in "iu" and np.all(np.diff(times) > 0)
    assert times[0] >= CLOCK.start and times[-1] < CLOCK.stop
    arrivals = np.bincount(d.arrival, minlength=144)
    new_service = np.diff(arrivals.cumsum() // PROFILES[profile], prepend=0)
    assert np.array_equal(funded, new_service[times])
    assert np.array_equal(funded, list(map(len, bought)))

    # Every retained slot must precede the vessel's next consecutive visit.
    wait = np.zeros(144, int)
    wait[times] = list(map(len, retained))
    live = arrivals + np.roll(wait, 1)
    assert np.array_equal(np.flatnonzero(live), times)
    ids = np.concatenate(retained)
    assert ids.dtype.kind in "iu" and np.all((0 <= ids) & (ids < n))
    stop = np.bincount(ids, minlength=n)
    assert (stop <= 5).all() and np.array_equal(path.stop, stop)
    visits = np.repeat(times, wait[times])
    lag = visits - d.arrival[ids]
    assert np.all((lag >= 0) & (lag < stop[ids]))
    # Survivors keep admission order. Strict ordering within a tick excludes duplicates.
    admission = d.arrival[ids]*n + ids
    assert np.all((visits[1:] != visits[:-1]) | (admission[1:] > admission[:-1]))

    # Recompute fatigue across empty clock intervals as well.
    load = np.zeros(144)
    for now in CLOCK:
        load[now+1] = .85*load[now] + .15*int(wait[now])/CAPACITY
    cap = CAPACITY - (48*load).astype(int)
    assert np.array_equal(capacities, cap[times])
    free = live - np.bincount(d.arrival[stop == 5] + 5, minlength=144)
    assert np.all(wait <= np.minimum(free, cap))
    assert 0 <= row["denied"] <= np.maximum(free-cap, 0).sum()
    congestion = (.02*wait**2/CAPACITY + .015*load*wait).sum()
    idle = .003 * (np.minimum(free, cap) - wait).sum()
    assert isclose(congestion, row["congestion"], abs_tol=1e-8, rel_tol=0)
    assert isclose(idle, row["idle"], abs_tol=1e-8, rel_tol=0)

    # Identify purchases and successes on the independent vessel-age fault grid.
    recipients = np.concatenate(bought)
    assert recipients.dtype.kind in "iu" and np.all((0 <= recipients) & (recipients < n))
    paid_age = np.repeat(times, funded) - d.arrival[recipients]
    assert np.all((paid_age >= 0) & (paid_age <= stop[recipients]))
    paid = np.zeros((n, 6), bool)
    paid[recipients, paid_age] = True
    calls = paid.sum(1)
    assert calls.max() <= 2 and calls.sum() == len(recipients) == n // PROFILES[profile]
    assert row["quota"] == row["queries"] == len(recipients)
    assert row["scored_queries"] == calls[d.scored].sum()
    delivered = paid & (np.random.default_rng(tape).random((n, 6)) >= .15)
    assert np.array_equal(path.replies, delivered.sum(1))
    assert row["failures"] == len(recipients) - delivered.sum()
    reply = np.zeros_like(paid, dtype=int)
    reply[delivered] = d.detail[delivered]
    assert np.all((reply[delivered] >= 1) & (reply[delivered] <= DETAILS))
    adjustment = np.zeros_like(paid, dtype=float)
    adjustment[delivered] = law.log_ratio[d.observed[delivered] // KINDS, reply[delivered]-1]
    memory = np.zeros_like(adjustment)
    for j in range(1, 6):
        memory[:, j] = .65 * (memory[:, j-1] + adjustment[:, j-1])

    # Build one flat table of visible decision points. The fresh reply
    # replaces any stale paid detail. Posterior evidence instead accumulates.
    ship, age = np.nonzero(np.arange(6) <= stop[:, None])
    tick = d.arrival[ship] + age
    plain = d.observed[ship, age]
    prior = table[plain, 0]
    odds = _logit(.75*panel.forecasts[ship, age, int(task == "sparse")] + .25*prior)
    old = memory[ship, age]
    before, after = _prob(odds+old), _prob(odds+(old+adjustment[ship, age]))
    gain = law.gain[plain // KINDS, np.rint(200*before).astype(int)]
    active = paid[ship, age]
    # Expected gain already discounts faults. Every attempt consumes service.
    information = np.bincount(ship[active], gain[active], minlength=n)
    assert np.allclose(path.information, information, rtol=0, atol=1e-11)
    assert isclose(row["information"], information.sum(), abs_tol=1e-8, rel_tol=0)
    prev = np.where(age > 0, reply[ship, age-1], 0)
    stale = np.where(prev, DETAILS+prev, 0)
    fresh = reply[ship, age]
    post = table[plain + np.where(fresh, fresh, stale)]
    risk = _prob(odds + _logit(post[:, 0]) - _logit(prior))
    terminal = age == stop[ship]
    assert np.allclose(path.risk, risk[terminal], rtol=0, atol=1e-11)
    assert np.allclose(path.belief, after[terminal], rtol=0, atol=1e-11)
    assert row["ticks"] == stop[d.scored].sum() and row["full_ticks"] == stop.sum()
    assert row["immediate"] == (stop[d.scored] == 0).sum()
    assert row["full_immediate"] == (stop == 0).sum()

    if actor is None:
        return
    # Audit both decisions independently using cross-sectional sorts by time.
    base = table[plain + stale]
    start = _prob(odds + (_logit(base[:, 0]) - _logit(prior)))
    priority = base[:, 3] + .4*np.minimum(4*start, 1-start)
    count = paid.cumsum(1)[ship, age]
    pressure = live[tick] / cap[tick]
    score = priority + _adjustment(actor[0], before, age, count-active, load[tick], pressure, gain)
    winners = _rank(ship, age, tick, count-active < 2, score, new_service)
    assert np.array_equal(ship[winners], recipients)
    margin = np.minimum(4*risk, 1-risk) - post[:, 1]
    requested = np.bincount(tick[margin > 0], minlength=144)
    price = .04*np.minimum(cap, requested)/CAPACITY + .015*load - .003 + .01*panel.pressure
    score = (margin-price[tick])/.07 + _adjustment(actor[1], after, age, count,
                                                 load[tick], pressure, gain)
    request = (age < 5) & (score.round(10) > 0)
    chosen = _rank(ship, age, tick, request, margin, cap)
    assert len(chosen) == len(ids) and not terminal[chosen].any()
    assert row["denied"] == request.sum() - len(chosen)
