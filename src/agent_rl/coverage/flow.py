"""Constrained watch allocation using only the actual, paid history of a vessel."""
import numpy as np

from ..belief.flow import Path
from ..belief.model import logit
from ..nprank.rank import sigmoid
from ..traffic import prior
from ..traffic.env import CAPACITY, CLOCK, PROFILES, resources
from ..utility.flow import continue_score, purchase_score

# Each arrival funds units of watch capacity. One vessel waiting ten minutes
# consumes 20 units, and borrowing against later arrivals is prohibited.
GRANT = {"sparse": 23, "slow": 36}
COST = 20
DEADLINE = 4


def project(age, margin, price, score, capacity, available):
    """Only trim or reorder the supervised shortlist on the realized state."""
    if available < 0 or capacity < 0:
        raise ValueError("Negative watch capacity")
    request = np.flatnonzero((age < 5) & (((margin - price) / .07).round(10) > 0))
    order = np.argsort(-margin[request].round(10), kind="stable")
    eligible = np.zeros(len(age), bool)
    eligible[request[order[:capacity]]] = True
    # Work in original admission order for ties, even after the first sort.
    candidate = np.flatnonzero(eligible & (age < DEADLINE) & (score.round(10) > 0))
    chosen = np.argsort(-score[candidate].round(10), kind="stable")[:available]
    keep = np.zeros(len(age), bool)
    keep[candidate[chosen]] = True
    return keep, max(0, len(request) - capacity)


def rollout(group, task, profile, tape, table, law, value, actor, *, trace=False):
    """Run the utility query action, then project the learned waiting action.

    The supervised envelope sees only replies delivered by this policy.
    It cannot simulate another buyer and read that buyer's counterfactual replies.
    """
    if actor.shape != (2, 8) or not np.isfinite(actor).all():
        raise ValueError("Invalid scheduling policy")
    panel = group.base
    day = panel.day
    col = int(task == "sparse")
    n = len(day.arrival)
    fault = np.random.default_rng(tape).random((n, 6)) < .15
    calls, evidence, replies = np.zeros((3, n), int)
    memory, information, risk, belief = np.zeros((4, n))
    stop = np.full(n, -1, int)
    waiting = np.empty(0, int)
    issued = seen = failed = denied = spent = 0
    load = idle = congestion = 0.
    ledger = []
    for now in CLOCK:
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
        neutral = logit(table[plain, 0])
        public = logit(.75 * panel.forecasts[live, age, col] + .25 * table[plain, 0])
        old = table[plain + evidence[live]]
        p = sigmoid(public + (logit(old[:, 0]) - neutral))
        priority = old[:, 3] + .4 * np.minimum(4*p, 1-p)
        forecast = logit(group.predictions["dual"][live, age, col])
        before = sigmoid(forecast + memory[live])
        gain = value.expected(state, before)
        score = purchase_score(priority, before, value.cut, gain, age, calls[live],
                               load, pressure, actor[0])
        eligible = np.flatnonzero(calls[live] < 2)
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
        risk[live] = sigmoid(public + logit(post[:, 0]) - neutral)
        belief[live] = sigmoid(public + memory[live])
        margin = np.minimum(4*risk[live], 1-risk[live]) - post[:, 1]
        price = (.04 * min(cap, int((margin > 0).sum())) / CAPACITY
                 + .015 * load - .003 + .01 * panel.pressure[now])
        score = continue_score(margin, price, after, value.cut, age, calls[live],
                               load, pressure, actor[1])
        budget = GRANT[task] * seen // COST
        keep, blocked = project(age, margin, price, score, cap, budget - spent)
        waiting = live[keep]
        spent += len(waiting)
        if spent > budget:
            raise ValueError("Borrowed watch slots")
        stop[live[~keep]] = age[~keep]
        denied += blocked
        extra, unused, load = resources(load, len(waiting), min(cap, int((age < 5).sum())))
        congestion += extra
        idle += unused
        if trace:
            ledger.append((now, k, recipients.copy(), waiting.copy(), cap))
        memory[waiting] *= .65
        evidence[live] = 0
        evidence[delivered] = prior.DETAILS + reply

    if (len(waiting) or not np.all((0 <= stop) & (stop <= DEADLINE)) or (calls > 2).any()
            or spent != stop.sum() or int(calls.sum()) != issued or issued != n // PROFILES[profile]
            or replies.sum() != issued - failed):
        raise ValueError("Unbalanced day")
    path = Path(risk, belief, stop, replies, information, ledger)
    # The scoring mask is used only for settlement, after the final decision.
    mask = day.scored
    row = dict(n=int(mask.sum()), full_n=n, ticks=int(stop[mask].sum()), full_ticks=spent,
               queries=issued, quota=n // PROFILES[profile], failures=failed, denied=denied,
               scored_queries=int(calls[mask].sum()), immediate=int((stop[mask] == 0).sum()),
               full_immediate=int((stop == 0).sum()), information=round(float(information.sum()), 9),
               congestion=round(float(congestion), 9), idle=round(float(idle), 9))
    return row, path
