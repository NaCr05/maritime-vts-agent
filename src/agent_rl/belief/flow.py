"""Simulate a shared desk. The hidden event and the scoring masks are evaluation-only."""
from dataclasses import dataclass

import numpy as np

from ..nprank.rank import sigmoid
from ..scheduling import recall
from ..traffic import prior
from ..traffic.env import CAPACITY, CLOCK, PROFILES, resources
from .model import entropy, logit

# Query priority and continuation request. The last component is the
# normalized pre-purchase mutual information, hidden in the ablation.
INITIAL = np.array([[0., .10, .06, -.06, .12, -.05, -.06, .02, .3],
                    [-.04, .10, .04, -.03, .03, -.02, -.03, .02, .02]])
SUPERVISED = np.zeros_like(INITIAL)
INFO = SUPERVISED.copy()
INFO[0, -1] = INITIAL[0, -1]


@dataclass
class Path:
    risk: np.ndarray
    belief: np.ndarray
    stop: np.ndarray
    replies: np.ndarray
    information: np.ndarray
    ledger: list


def features(b, age, calls, load, cap, gain):
    uncertainty = entropy(b)
    return np.column_stack((np.ones(len(b)), uncertainty, b, age/5, b*(1-b)*4,
                            calls/2, uncertainty*load, (len(b)/cap)*uncertainty,
                            np.minimum(3., gain*20)))


def rollout(panel, task, profile, tape, table, law, actor, *, trace=False):
    """Update a discounted log likelihood for delivered messages and allocate on belief."""
    day = panel.day
    n = len(day.arrival)
    period = PROFILES[profile]
    fault = np.random.default_rng(tape).random((n, 6)) < .15
    calls, evidence, replies = np.zeros((3, n), int)
    memory, information, risk, belief = np.zeros((4, n))
    stop = np.full(n, -1, int)
    waiting = np.empty(0, int)
    issued = seen = failed = denied = 0
    load = idle = congestion = 0.
    ledger = []
    for now in CLOCK:
        new = day.batches[now]
        seen += len(new)
        k = seen // period - issued
        issued += k
        live = np.concatenate((waiting, new))
        if not len(live):
            load *= .85
            continue
        age = now - day.arrival[live]
        cap = CAPACITY - int(48*load)
        plain = day.observed[live, age]
        state = plain // prior.KINDS
        f = panel.forecasts[live, age, int(task == "sparse")]
        public = .75*f + .25*table[plain, 0]
        log_odds = logit(public)
        before = sigmoid(log_odds + memory[live])
        gain = law.expected(state, before)
        base = table[plain+evidence[live]]
        offset = logit(base[:, 0]) - logit(table[plain, 0])
        p = sigmoid(log_odds + offset)
        priority = base[:, 3] + .4 * np.minimum(4*p, 1-p)
        x = features(before, age, calls[live], load, cap, gain)
        score = priority + np.sum(x*actor[0], axis=1)
        eligible = np.flatnonzero(calls[live] < 2)
        buy = eligible[np.argsort(-score[eligible].round(10), kind="stable")[:k]]
        if len(buy) != k:
            raise ValueError("Insufficient eligible recipients")
        recipients = live[buy]
        calls[recipients] += 1
        ok = buy[~fault[recipients, age[buy]]]
        failed += k - len(ok)
        delivered = live[ok]
        # Only this line opens the hidden channel, and only after a successful grant.
        value = day.detail[delivered, age[ok]]
        evidence[delivered] = value
        replies[delivered] += 1
        memory[delivered] += law.log_ratio[state[ok], value-1]
        information[recipients] += gain[buy]
        b = sigmoid(log_odds + memory[live])
        # Shared supervised prior is allowed to retain a reply for one further tick.
        post = table[plain+evidence[live]]
        risk[live] = sigmoid(log_odds + logit(post[:, 0]) - logit(table[plain, 0]))
        belief[live] = b
        margin = np.minimum(4*risk[live], 1-risk[live]) - post[:, 1]
        price = (.04*min(cap, int((margin > 0).sum()))/CAPACITY
                 + .015*load - .003 + .01*panel.pressure[now])
        w = features(b, age, calls[live], load, cap, gain)
        logit_wait = (margin-price)/.07 + np.sum(w*actor[1], axis=1)
        request = np.flatnonzero((age < 5) & (logit_wait.round(10) > 0))
        keep = np.zeros(len(live), bool)
        keep[request[np.argsort(-margin[request].round(10), kind="stable")[:cap]]] = True
        waiting = live[keep]
        stop[live[~keep]] = age[~keep]
        denied += len(request) - len(waiting)
        extra, unused, load = resources(load, len(waiting), min(cap, int((age < 5).sum())))
        congestion += extra
        idle += unused
        if trace:
            ledger.append((now, k, recipients.copy(), waiting.copy(), cap))
        memory[waiting] *= .65
        evidence[live] = 0
        evidence[delivered] = prior.DETAILS + value

    if (len(waiting) or (stop < 0).any() or (stop > 5).any() or (calls > 2).any()
            or int(calls.sum()) != issued or issued != n // period or replies.sum() != issued-failed):
        raise ValueError("Unbalanced all-day ledger")
    path = Path(risk, belief, stop, replies, information, ledger)
    # No label or identity mask has been consumed until here.
    mask = day.scored
    row = dict(n=int(mask.sum()), full_n=n, ticks=int(stop[mask].sum()), full_ticks=int(stop.sum()),
               queries=issued, quota=n//period, failures=failed, denied=denied,
               scored_queries=int(calls[mask].sum()), immediate=int((stop[mask] == 0).sum()),
               full_immediate=int((stop == 0).sum()), information=round(float(information.sum()), 9),
               congestion=round(float(congestion), 9), idle=round(float(idle), 9))
    return row, path


def evaluate(day, task, row, path, score, alert):
    y, mask = day.labels[task], day.scored
    miss, false = y & ~alert, ~y & alert
    matched = recall.at_recall(score, y, mask)
    return dict(row, positive=int(y[mask].sum()), full_positive=int(y.sum()),
                miss=int(miss[mask].sum()), false_alarm=int(false[mask].sum()),
                full_miss=int(miss.sum()), full_false_alarm=int(false.sum()),
                immediate_pos=int((y & mask & (path.stop == 0)).sum()),
                immediate_miss=int((miss & mask & (path.stop == 0)).sum()),
                **{"roc_"+k: v for k, v in matched.items()})
