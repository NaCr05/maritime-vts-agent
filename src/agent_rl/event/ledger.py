"""Reconstruct reserve balances, delayed feedback and both rankings independently."""
import numpy as np

from docs.belief import ledger as ref
from docs.utility.ledger import _rank
from ..coverage.flow import COST, DEADLINE, GRANT
from ..traffic.env import CAPACITY, CLOCK
from ..traffic.prior import DETAILS, KINDS
from ..utility.calibrate import decision
from . import risk


def _thresholds(day, task, scores, init, online):
    """Close-of-day audit using differences of prefix sums, not the online queue."""
    cut = np.full(144, init["threshold"] if isinstance(init, dict) else init, float)
    bad = np.full(144, isinstance(init, dict) and init["feasible"] is False, bool)
    if not online:
        return cut, bad
    due = day.arrival + risk.LAG
    observable = due < CLOCK.stop
    bins = np.searchsorted(risk.GRID, scores[observable], side="right")
    labels = day.labels[task][observable]
    bucket = (2*due[observable] + labels)*risk.WIDTH + bins
    x = np.bincount(bucket, minlength=144*2*risk.WIDTH).reshape(144, 2, -1).cumsum(0)
    x[risk.WINDOW:] -= x[:-risk.WINDOW].copy()
    neg, pos = x.sum(2).T
    active = np.flatnonzero(np.minimum(neg, pos) >= risk.MIN_CLASS)
    fn = x[active, 1, :-1].cumsum(1)
    ok = 10*(fn+1) <= pos[active, None]+1
    index = np.maximum(0, ok.sum(1)-1)
    cut[active] = risk.GRID[index]
    fp = neg[active] - x[active, 0, :-1].cumsum(1)[np.arange(len(active)), index]
    bad[active] = (~ok.any(1)) | (5*(fp+1) > 4*(neg[active]+1))
    return cut, bad


def _durations(day, row, path):
    actions = path.actions
    assert actions.shape == (len(day.arrival), 6) and actions.dtype.kind == "i"
    assert np.all((-2 <= actions) & (actions <= 3))
    assert np.array_equal(actions == -2, np.arange(6) > path.stop[:, None])
    assert np.array_equal(actions == 0, np.arange(6) == path.stop[:, None])
    assert np.all(np.maximum(0, actions) <= np.maximum(0, DEADLINE - np.arange(6)))
    reserved = np.zeros_like(actions, int)
    signals = day.observed // KINDS % 3
    interrupts = released = 0
    for j in range(1, 6):
        outstanding = np.maximum(0, np.maximum(reserved[:, j-1], actions[:, j-1])-1)
        early = (outstanding > 0) & (signals[:, j] != signals[:, j-1])
        interrupts += int(early.sum())
        released += int(outstanding[early].sum())
        reserved[:, j] = np.where(early, 0, outstanding)
    assert np.array_equal(reserved > 0, actions == -1), "Incorrect event wake"
    assert row["released"] == released and row["interrupts"] == interrupts
    assert row["visits"] == (actions >= 0).sum() and row["slept"] == (actions == -1).sum()
    for i in (1, 2, 3):
        assert row[f"hold{i}"] == (actions == i).sum()
    assert row["full_ticks"] == np.maximum(actions, 0).sum() - released
    return reserved


def audit(group, task, profile, tape, table, law, value, init, actor, row, path, *,
          online=True, single=False):
    if not __debug__:
        raise RuntimeError("Ledger assertions require Python without -O")
    panel, day = group.base, group.base.day
    ref.check(panel, task, profile, tape, table, law, row, path)
    assert actor.shape == (3, 8) and np.isfinite(actor).all()
    assert (path.stop <= DEADLINE).all()
    scores = decision(group, task, path, table, "dual")
    assert np.array_equal(path.score, scores), "Incorrect terminal evidence"
    cuts, bad = _thresholds(day, task, scores, init, online)
    end = day.arrival + path.stop
    assert np.array_equal(path.cut, cuts[end]), "Incorrect terminal thresholds"
    assert np.array_equal(path.alert, scores >= cuts[end]), "Incorrect alarms"
    assert row["infeasible_flags"] == bad[end].sum()
    assert row["cut_sum"] == np.rint(cuts[end]*1_000_000).sum()
    assert row["cut_updates"] == np.count_nonzero(np.diff(cuts[:CLOCK.stop]))
    reserved = _durations(day, row, path)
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
    cut = cuts[tick]
    ratio = (1-cut)/cut
    near = np.minimum(ratio * before, 1-before)
    b = np.linspace(0, 1, 1001)[np.rint(1000*before).astype(int)]
    message = value.probabilities[plain // KINDS]
    future_cost = np.minimum(((1-b)[:, None]*message[:, 0]),
                             (ratio*b)[:, None]*message[:, 1]).sum(1)
    gain = .85*np.maximum(0., np.minimum(1-b, ratio*b)-future_cost)
    start = ref._prob(odds + (ref._logit(old[:, 0]) - neutral))
    priority = old[:, 3] + .4 * np.minimum(4*start, 1-start)
    inputs = np.column_stack((5*gain, near, before, before >= cut, age/5,
                              prior_calls/2, 5*gain*load, near*pressure))
    score = .02 * priority + gain + (inputs * actor[0]).sum(1)
    residual = reserved[ship, age]
    awake = residual == 0
    winners = _rank(ship, age, tick, awake & (prior_calls < 2), score, quota, 8)
    assert np.array_equal(ship[winners], buyers), "Incorrect purchase order"

    prediction = ref._prob(odds + ref._logit(post[:, 0]) - neutral)
    margin = np.minimum(4*prediction, 1-prediction) - post[:, 1]
    positive = np.bincount(tick[margin > 0], minlength=144)
    price = .04 * np.minimum(positive, capacity) / CAPACITY + .015 * fatigue - .003 + .01 * panel.pressure
    base = (margin-price[tick]) / .07
    request = awake & (age < 5) & (base.round(10) > 0)
    remaining = capacity - np.bincount(tick[~awake], minlength=144)
    shortlist = _rank(ship, age, tick, request, margin, remaining, 10)
    assert row["denied"] == request.sum() - len(shortlist), "Incorrect physical denial count"
    eligible = np.zeros(len(tick), bool)
    eligible[shortlist] = True
    near = np.minimum(ratio * after, 1-after)
    inputs = np.column_stack((np.ones_like(after), near, after, after >= cut,
                              age/5, calls/2, near*load, near*pressure))
    score = .35*base/(1+np.abs(base)) + (inputs*actor[1]).sum(1)
    timer = (.05 + near + .35*(after >= cut) - .25*age/DEADLINE - .2*load
             - .1*pressure + (inputs*actor[2]).sum(1))
    valid = eligible & (age < DEADLINE) & (score.round(10) > 0)
    room -= np.bincount(tick, weights=residual, minlength=144).astype(int)
    assert np.all(room >= 0), "Missing reserve"
    chosen = _rank(ship, age, tick, valid, score, room, 10)
    grants = np.zeros(len(age), int)
    grants[chosen] = 1
    if not single:
        for length, boundary in ((2, .55), (3, 1.)):
            room -= np.bincount(tick[chosen], minlength=144)
            seats = CAPACITY-48 - np.bincount(tick[residual >= length], minlength=144)
            assert np.all(seats >= 0) and np.all(room >= 0)
            valid = (grants == length-1) & (age + length <= DEADLINE) & (timer.round(10) >= boundary)
            chosen = _rank(ship, age, tick, valid, timer, np.minimum(room, seats), 10)
            grants[chosen] = length
    assert np.array_equal(np.where(awake, grants, -1), path.actions[ship, age]), "Incorrect grant or timer"
