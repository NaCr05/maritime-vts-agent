"""Independent batched reconstruction of payments, watch limits and allocation ranks."""
import numpy as np

from docs.belief import ledger as ref
from docs.utility.ledger import _rank
from ..traffic.env import CAPACITY, CLOCK
from ..traffic.prior import DETAILS, KINDS
from .flow import COST, DEADLINE, GRANT


def audit(group, task, profile, tape, table, law, value, actor, row, path):
    """Inspect traced transactions without invoking the policy or reading unbought messages."""
    if not __debug__:
        raise RuntimeError("Ledger assertions require Python without -O")
    panel = group.base
    day = panel.day
    ref.check(panel, task, profile, tape, table, law, row, path)
    assert actor.shape == (2, 8) and np.isfinite(actor).all()
    assert (path.stop <= DEADLINE).all(), "Exceeded individual watch deadline"
    times, issued, bought, kept, _ = zip(*path.ledger, strict=True)
    quota, waits = np.zeros((2, 144), int)
    quota[list(times)] = issued
    waits[list(times)] = [len(v) for v in kept]
    seen = np.bincount(day.arrival, minlength=144).cumsum()
    allowed = seen * GRANT[task] // COST
    spent = waits.cumsum()
    assert np.all(spent <= allowed), "Borrowed from future arrivals"
    room = allowed - spent + waits
    fatigue = np.zeros(144)
    for t in CLOCK:
        fatigue[t+1] = .85 * fatigue[t] + .15 * int(waits[t]) / CAPACITY
    capacity = CAPACITY - (48 * fatigue).astype(int)

    buyers = np.concatenate(bought)
    paid = np.zeros((len(day.arrival), 6), bool)
    paid[buyers, np.repeat(times, issued) - day.arrival[buyers]] = True
    success = paid & (np.random.default_rng(tape).random(paid.shape) >= .15)
    reply = np.zeros(paid.shape, int)
    reply[success] = day.detail[success]
    llr = np.zeros(paid.shape)
    llr[success] = law.log_ratio[day.observed[success] // KINDS, reply[success]-1]
    memory = np.zeros_like(llr)
    for j in range(1, 6):
        memory[:, j] = .65 * (memory[:, j-1] + llr[:, j-1])

    ship, age = np.nonzero(np.arange(6) <= path.stop[:, None])
    tick = day.arrival[ship] + age
    plain = day.observed[ship, age]
    load = fatigue[tick]
    pressure = np.minimum(3., np.bincount(tick, minlength=144)[tick] / capacity[tick])
    calls = paid.cumsum(1)[ship, age]
    prior_calls = calls - paid[ship, age]
    previous = np.where(age, reply[ship, age-1], 0)
    stale = np.where(previous, DETAILS + previous, 0)
    current = reply[ship, age]
    old = table[plain + stale]
    post = table[plain + np.where(current, current, stale)]
    col = int(task == "sparse")
    public = table[plain, 0]
    neutral = ref._logit(public)
    odds = ref._logit(.75 * panel.forecasts[ship, age, col] + .25 * public)
    forecast = ref._logit(group.predictions["dual"][ship, age, col])
    before = ref._prob(forecast + memory[ship, age])
    after = ref._prob(forecast + (memory[ship, age] + llr[ship, age]))
    ratio = (1-value.cut) / value.cut
    near = np.minimum(ratio * before, 1-before)
    gain = value.gain[plain // KINDS, np.rint(1000 * before).astype(int)]
    risk = ref._prob(odds + (ref._logit(old[:, 0]) - neutral))
    priority = old[:, 3] + .4 * np.minimum(4*risk, 1-risk)
    inputs = np.column_stack((5*gain, near, before, before >= value.cut, age/5,
                              prior_calls/2, 5*gain*load, near*pressure))
    score = .02 * priority + gain + (inputs * actor[0]).sum(1)
    winners = _rank(ship, age, tick, prior_calls < 2, score, quota, 8)
    assert np.array_equal(ship[winners], buyers), "Incorrect purchase order"

    risk = ref._prob(odds + ref._logit(post[:, 0]) - neutral)
    margin = np.minimum(4*risk, 1-risk) - post[:, 1]
    positive = np.bincount(tick[margin > 0], minlength=144)
    price = .04 * np.minimum(positive, capacity) / CAPACITY + .015 * fatigue - .003 + .01 * panel.pressure
    base = (margin-price[tick]) / .07
    request = (age < 5) & (base.round(10) > 0)
    shortlist = _rank(ship, age, tick, request, margin, capacity, 10)
    assert row["denied"] == request.sum() - len(shortlist), "Incorrect physical denial count"
    eligible = np.zeros(len(tick), bool)
    eligible[shortlist] = True
    near = np.minimum(ratio * after, 1-after)
    inputs = np.column_stack((np.ones_like(after), near, after, after >= value.cut,
                              age/5, calls/2, near*load, near*pressure))
    score = base + (inputs * actor[1]).sum(1)
    valid = eligible & (age < DEADLINE) & (score.round(10) > 0)
    selected = _rank(ship, age, tick, valid, score, room, 10)
    assert len(selected) == row["full_ticks"] and (age[selected] < path.stop[ship[selected]]).all(), (
        "Incorrect guarded allocation")
