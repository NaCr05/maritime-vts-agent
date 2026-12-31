"""Interruptible watch commitments on the shared AIS clock."""
from dataclasses import dataclass

import numpy as np

from ..belief.flow import Path
from ..belief.model import logit
from ..coverage.flow import COST, DEADLINE, GRANT, project
from ..nprank.rank import sigmoid
from ..traffic import prior
from ..traffic.env import CAPACITY, CLOCK, PROFILES, resources
from ..utility.flow import boundary_distance, purchase_score
from . import risk

MYOPIC = np.zeros((3, 8))
FIELDS = ("visits", "hold1", "hold2", "hold3", "interrupts", "slept", "released",
          "cut_updates", "infeasible_flags", "cut_sum")
# Load is a convex combination of its previous value and a fraction in [0,1].
# Hence all future ticks can honor this many reservations without future data.
FLOOR = CAPACITY - 48


@dataclass
class EventPath(Path):
    score: np.ndarray
    cut: np.ndarray
    alert: np.ndarray
    actions: np.ndarray  # -2 absent, -1 committed, 0 terminate, 1..3 funded duration


def _best(mask, score, limit):
    indices = np.flatnonzero(mask)
    return indices[np.argsort(-score[indices].round(10), kind="stable")[:limit]]


def allocate(age, margin, price, score, timer, reserved, cap, room):
    """Fund immediate watch first, then extend contracts one layer at a time."""
    free = cap - np.count_nonzero(reserved)
    if free < 0 or room < 0:
        raise ValueError("Unfunded watch commitment")
    request = (reserved == 0) & (age < 5) & (((margin-price)/.07).round(10) > 0)
    eligible = np.zeros(len(age), bool)
    eligible[_best(request, margin, free)] = True
    candidate = eligible & (age < DEADLINE) & (score.round(10) > 0)
    first = _best(candidate, score, room)
    grants = np.zeros(len(age), int)
    grants[first] = 1
    room -= len(first)
    for length, boundary in ((2, .55), (3, 1.)):
        if room == 0:
            break
        free_later = FLOOR - np.count_nonzero(reserved >= length)
        extend = (grants == length-1) & (age + length <= DEADLINE) & (timer.round(10) >= boundary)
        chosen = _best(extend, timer, min(room, free_later))
        grants[chosen] = length
        room -= len(chosen)
    return grants, max(0, int(request.sum()) - free)


def _preferences(margin, price, b, cut, age, calls, load, pressure, actor):
    near = boundary_distance(b, cut)
    features = np.column_stack((np.ones_like(b), near, b, b >= cut, age/5, calls/2,
                                near*load, near*pressure))
    raw = (margin-price)/.07
    # Preserve supervised order at zero weights but give the residual a useful
    # range in which to veto even a high-margin candidate.
    score = .35 * raw/(1+np.abs(raw)) + (features*actor[1]).sum(1)
    timer = (.05 + near + .35*(b >= cut) - .25*age/DEADLINE - .2*load - .1*pressure
             + (features*actor[2]).sum(1))
    return score, timer


def rollout(group, task, profile, tape, table, law, value, init, actor, *,
            online=True, single=False, trace=False):
    """One controller per replay. Commitments consume resources on every elapsed tick."""
    if actor.shape != MYOPIC.shape or not np.isfinite(actor).all():
        raise ValueError("Invalid event actor")
    controller = risk.Controller(init, online=online)
    panel = group.base
    day = panel.day
    col = int(task == "sparse")
    n = len(day.arrival)
    fault = np.random.default_rng(tape).random((n, 6)) < .15
    calls, evidence, replies, due, last = np.zeros((5, n), int)
    memory, information, prediction, belief, cuts = np.zeros((5, n))
    scores = np.full(n, np.nan)
    actions = np.full((n, 6), -2, np.int8)
    stop = np.full(n, -1, int)
    waiting = np.empty(0, int)
    issued = seen = failed = denied = spent = 0
    changes = infeasible = slept = interrupts = released = 0
    load = idle = congestion = 0.
    ledger = []
    for now in CLOCK:
        previous = controller.cut
        cut = controller.advance(now, day.batches, scores, day.labels[task])
        changes += int(cut != previous)
        new = day.batches[now]
        seen += len(new)
        k = seen // PROFILES[profile] - issued
        issued += k
        live = np.concatenate((waiting, new))
        if not len(live):
            load *= .85
            continue
        age = now - day.arrival[live]
        cap = CAPACITY - int(48 * load)
        pressure = min(3., len(live) / cap)
        plain = day.observed[live, age]
        state = plain // prior.KINDS
        signal = state % 3
        reserved = np.maximum(due[live] - now, 0)
        wake = (reserved > 0) & (signal != last[live])
        interrupts += int(wake.sum())
        released += int(reserved[wake].sum())
        reserved[wake] = 0
        last[live] = signal
        asleep = reserved > 0
        slept += int(asleep.sum())

        # A sleeping vessel still occupies its slot. It cannot compete for
        # queries until a bulletin change or expiry of the prepaid duration.
        neutral = logit(table[plain, 0])
        public = logit(.75 * panel.forecasts[live, age, col] + .25 * table[plain, 0])
        old = table[plain + evidence[live]]
        p = sigmoid(public + (logit(old[:, 0]) - neutral))
        priority = old[:, 3] + .4 * np.minimum(4*p, 1-p)
        forecast = logit(group.predictions["dual"][live, age, col])
        before = sigmoid(forecast + memory[live])
        gain = value.expected(state, before, cut)
        score = purchase_score(priority, before, cut, gain, age, calls[live],
                               load, pressure, actor[0])
        eligible = np.flatnonzero(~asleep & (calls[live] < 2))
        buy = eligible[np.argsort(-score[eligible].round(8), kind="stable")[:k]]
        if len(buy) != k:
            raise ValueError("Insufficient eligible recipients")
        recipients = live[buy]
        calls[recipients] += 1
        ok = buy[~fault[recipients, age[buy]]]
        failed += k - len(ok)
        delivered = live[ok]
        information[recipients] += law.expected(state[buy], sigmoid(public[buy] + memory[recipients]))
        reply = day.detail[delivered, age[ok]]
        evidence[delivered] = reply
        replies[delivered] += 1
        memory[delivered] += law.log_ratio[state[ok], reply - 1]

        after = sigmoid(forecast + memory[live])
        post = table[plain + evidence[live]]
        prediction[live] = sigmoid(public + logit(post[:, 0]) - neutral)
        belief[live] = sigmoid(public + memory[live])
        margin = np.minimum(4*prediction[live], 1-prediction[live]) - post[:, 1]
        price = (.04 * min(cap, int((margin > 0).sum())) / CAPACITY
                 + .015 * load - .003 + .01 * panel.pressure[now])
        room = GRANT[task] * seen // COST - spent - int(reserved.sum())
        score, timer = _preferences(margin, price, after, cut, age, calls[live],
                                    load, pressure, actor)
        if single:
            chosen, blocked = project(age, margin, price, score, cap, room)
            grants = chosen.astype(int)
        else:
            grants, blocked = allocate(age, margin, price, score, timer, reserved, cap, room)
        if grants.sum() > room:
            raise ValueError("Borrowed from future arrivals")
        actions[live, age] = np.where(asleep, -1, grants)
        due[live] = now + reserved + grants
        keep = asleep | (grants > 0)
        waiting = live[keep]
        spent += len(waiting)
        # Close once, using this tick's threshold and the paid likelihood
        # recovered exactly as in utility.calibrate.decision.
        done = live[~keep]
        stop[done] = age[~keep]
        paid = logit(belief[done]) - public[~keep]
        scores[done] = sigmoid(forecast[~keep] + paid).round(6)
        cuts[done] = cut
        if controller.feasible is False:
            infeasible += len(done)
        denied += blocked
        extra, unused, load = resources(load, len(waiting), min(cap, int((age < 5).sum())))
        congestion += extra
        idle += unused
        if trace:
            ledger.append((now, k, recipients.copy(), waiting.copy(), cap))
        memory[waiting] *= .65
        evidence[live] = 0
        evidence[delivered] = prior.DETAILS + reply

    h1, h2, h3 = (int((actions == i).sum()) for i in (1, 2, 3))
    if (len(waiting) or not np.all((0 <= stop) & (stop <= DEADLINE)) or (calls > 2).any()
            or spent != stop.sum() or spent != h1 + 2*h2 + 3*h3 - released
            or h1 + h2 + h3 + slept != spent or not np.isfinite(scores).all()
            or int(calls.sum()) != issued or issued != n // PROFILES[profile]
            or replies.sum() != issued - failed):
        raise ValueError("Unbalanced event day")
    path = EventPath(prediction, belief, stop, replies, information, ledger,
                     scores, cuts, scores >= cuts, actions)
    mask = day.scored
    row = dict(n=int(mask.sum()), full_n=n, ticks=int(stop[mask].sum()), full_ticks=spent,
               queries=issued, quota=n // PROFILES[profile], failures=failed, denied=denied,
               scored_queries=int(calls[mask].sum()), immediate=int((stop[mask] == 0).sum()),
               full_immediate=int((stop == 0).sum()), information=round(float(information.sum()), 9),
               congestion=round(float(congestion), 9), idle=round(float(idle), 9),
               visits=n+spent-slept, hold1=h1, hold2=h2, hold3=h3, interrupts=interrupts,
               slept=slept, released=released, cut_updates=changes, infeasible_flags=infeasible,
               cut_sum=int(np.rint(1_000_000*cuts).sum()))
    return row, path
