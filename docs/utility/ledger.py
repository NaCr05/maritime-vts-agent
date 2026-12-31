"""Audit realized transactions without running either utility action head."""
import numpy as np

from docs.belief import ledger as reference
from src.agent_rl.traffic.env import CAPACITY, CLOCK
from src.agent_rl.traffic.prior import DETAILS, HISTORY, KINDS


def _rank(ship, age, tick, eligible, score, places, decimals):
    """Cross-sectional sort by clock, score, original arrival, then case-id row."""
    idx = np.flatnonzero(eligible)
    order = np.lexsort((ship[idx], -age[idx], -score[idx].round(decimals), tick[idx]))
    idx = idx[order]
    t = tick[idx]
    size = np.bincount(t, minlength=144)
    start = np.cumsum(size) - size
    return idx[np.arange(len(idx)) - start[t] < places[t]]


def check(group, task, profile, tape, table, law, value, actor, row, path):
    """Recover both orderings from all observed visits, including rejected waits."""
    base = group.base
    reference.check(base, task, profile, tape, table, law, row, path, actor=None)
    assert actor.shape == (2, 8) and np.isfinite(actor).all()
    assert 0 < value.cut < 1 and value.gain.shape == (HISTORY * 6, 1001)
    day = base.day
    times, issued, purchased, kept, _ = zip(*path.ledger, strict=True)
    ships = len(day.arrival)
    quota = np.zeros(144, int)
    quota[list(times)] = issued
    waiting = np.zeros(144, int)
    waiting[list(times)] = [len(v) for v in kept]
    fatigue = np.zeros(144)
    for t in CLOCK:
        fatigue[t+1] = .85 * fatigue[t] + .15 * int(waiting[t]) / CAPACITY
    capacity = CAPACITY - (48 * fatigue).astype(int)

    # Only successfully paid messages can affect this or a later visit.
    buyers = np.concatenate(purchased)
    purchase = np.zeros((ships, 6), bool)
    purchase[buyers, np.repeat(times, issued) - day.arrival[buyers]] = True
    delivered = purchase & (np.random.default_rng(tape).random(purchase.shape) >= .15)
    messages = np.zeros(purchase.shape, int)
    messages[delivered] = day.detail[delivered]
    llr = np.zeros(purchase.shape)
    llr[delivered] = law.log_ratio[day.observed[delivered] // KINDS, messages[delivered]-1]
    memory = np.zeros_like(llr)
    for j in range(1, 6):
        memory[:, j] = .65 * (memory[:, j-1] + llr[:, j-1])

    # Flatten all lived prefixes. A prior answer contributes to the supervised
    # table for one more tick and to the discounted log odds until termination.
    ship, age = np.nonzero(np.arange(6) <= path.stop[:, None])
    tick = day.arrival[ship] + age
    plain = day.observed[ship, age]
    load = fatigue[tick]
    density = np.minimum(3., np.bincount(tick, minlength=144)[tick] / capacity[tick])
    count = purchase.cumsum(1)[ship, age]
    prior_calls = count - purchase[ship, age]
    current = messages[ship, age]
    previous = np.where(age, messages[ship, age-1], 0)
    stale = np.where(previous, DETAILS + previous, 0)
    old = table[plain + stale]
    fresh = table[plain + np.where(current, current, stale)]

    col = int(task == "sparse")
    public = table[plain, 0]
    neutral = reference._logit(public)
    odds = reference._logit(.75 * base.forecasts[ship, age, col] + .25 * public)
    forecast = reference._logit(group.predictions["dual"][ship, age, col])
    before = reference._prob(forecast + memory[ship, age])
    after = reference._prob(forecast + (memory[ship, age] + llr[ship, age]))
    cutoff = value.cut
    ratio = (1-cutoff) / cutoff
    near = np.minimum(ratio * before, 1-before)
    gain = value.gain[plain // KINDS, np.rint(1000 * before).astype(int)]
    pre_risk = reference._prob(odds + (reference._logit(old[:, 0]) - neutral))
    priority = old[:, 3] + .4 * np.minimum(4 * pre_risk, 1-pre_risk)
    inputs = np.column_stack((5*gain, near, before, before >= cutoff, age/5,
                              prior_calls/2, 5*gain*load, near*density))
    score = .02 * priority + gain + (inputs * actor[0]).sum(1)
    winners = _rank(ship, age, tick, prior_calls < 2, score, quota, 8)
    assert np.array_equal(ship[winners], buyers), "Incorrect purchase order"

    risk = reference._prob(odds + reference._logit(fresh[:, 0]) - neutral)
    margin = np.minimum(4*risk, 1-risk) - fresh[:, 1]
    positive = np.bincount(tick[margin > 0], minlength=144)
    price = .04*np.minimum(positive, capacity)/CAPACITY + .015*fatigue - .003 + .01*base.pressure
    near = np.minimum(ratio * after, 1-after)
    inputs = np.column_stack((np.ones_like(after), near, after, after >= cutoff,
                              age/5, count/2, near*load, near*density))
    score = (margin-price[tick])/.07 + (inputs * actor[1]).sum(1)
    request = (age < 5) & (score.round(10) > 0)
    winners = _rank(ship, age, tick, request, margin, capacity, 10)
    selected = np.zeros(len(tick), bool)
    selected[winners] = True
    assert np.array_equal(selected, age < path.stop[ship]), "Incorrect waiting allocation"
    assert row["denied"] == request.sum() - len(winners), "Incorrect denial count"
