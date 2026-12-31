"""Query the vessels for which an answer can change expected decision cost."""
import numpy as np

from ..belief.flow import Path
from ..belief.model import logit
from ..nprank.rank import sigmoid
from ..traffic import prior
from ..traffic.env import CAPACITY, CLOCK, PROFILES, resources

BINS = 1000
MYOPIC = np.zeros((2, 8))


class Value:
    """One-step Bayes risk reduction under the frozen cost ratio (1-c)/c."""

    def __init__(self, probabilities, cutoff):
        law = np.asarray(probabilities, float)
        if (not 0 < cutoff < 1 or law.ndim != 3 or law.shape[1:] != (2, 9)
                or not (law > 0).all() or not np.allclose(law.sum(2), 1, atol=1e-8, rtol=0)):
            raise ValueError("Invalid operating point or reply probabilities")
        self.cut = float(cutoff)
        b = np.linspace(0, 1, BINS+1)[None, :, None]
        miss = b * ((1-cutoff)/cutoff)
        # Under each possible reply choose the less costly of alarming and clearing.
        later = np.minimum((1-b)*law[:, None, 0], miss*law[:, None, 1]).sum(2)
        self.gain = .85 * np.maximum(0, np.minimum(1-b, miss)[:, :, 0] - later)

    def expected(self, state, belief):
        return self.gain[state, np.rint(belief*BINS).astype(int)]


def boundary_distance(b, c):
    return np.minimum((1-c)/c*b, 1-b)


def purchase_score(priority, b, c, value, age, calls, load, pressure, weights):
    # A small supervised tie-breaker. The residual sees predicted benefit, not the reply.
    near = boundary_distance(b, c)
    x = np.column_stack((value*5, near, b, (b >= c), age/5, calls/2,
                         value*5*load, near*pressure))
    return .02*priority + value + (x*weights).sum(1)


def continue_score(margin, price, b, c, age, calls, load, pressure, weights):
    near = boundary_distance(b, c)
    x = np.column_stack((np.ones_like(b), near, b, (b >= c), age/5,
                         calls/2, near*load, near*pressure))
    return (margin-price)/.07 + (x*weights).sum(1)


def rollout(group, task, profile, tape, table, law, value, actor, *, trace=False):
    """Match belief.flow service, fault, memory and congestion dynamics exactly."""
    panel = group.base
    day = panel.day
    col = int(task == "sparse")
    transform = logit(group.predictions["dual"][:, :, col])
    n = len(day.arrival)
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
        k = seen // PROFILES[profile] - issued
        issued += k
        live = np.concatenate((waiting, new))
        if not len(live):
            load *= .85
            continue
        age = now - day.arrival[live]
        cap = CAPACITY - int(48*load)
        plain = day.observed[live, age]
        state = plain // prior.KINDS
        public = .75*panel.forecasts[live, age, col] + .25*table[plain, 0]
        log_odds = logit(public)
        base = table[plain+evidence[live]]
        offset = logit(base[:, 0]) - logit(table[plain, 0])
        p = sigmoid(log_odds + offset)
        priority = base[:, 3] + .4 * np.minimum(4*p, 1-p)
        before = sigmoid(transform[live,age] + memory[live])
        benefit = value.expected(state, before)
        pressure = min(3., len(live)/cap)
        score = purchase_score(priority, before, value.cut, benefit, age, calls[live],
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
        # The simulator reveals only purchased, successful replies at the current age.
        reply = day.detail[delivered, age[ok]]
        evidence[delivered] = reply
        replies[delivered] += 1
        # Retain the same reference MI diagnostic for all methods.
        information[recipients] += law.expected(state[buy], sigmoid(log_odds[buy]+memory[recipients]))
        memory[delivered] += law.log_ratio[state[ok], reply-1]
        after = sigmoid(transform[live,age] + memory[live])
        post = table[plain+evidence[live]]
        risk[live] = sigmoid(log_odds + logit(post[:, 0]) - logit(table[plain, 0]))
        belief[live] = sigmoid(log_odds + memory[live])
        margin = np.minimum(4*risk[live], 1-risk[live]) - post[:, 1]
        price = (.04*min(cap, int((margin > 0).sum()))/CAPACITY
                 + .015*load - .003 + .01*panel.pressure[now])
        wait_score = continue_score(margin,price,after,value.cut,age,calls[live],
                                    load,pressure,actor[1])
        request = np.flatnonzero((age < 5) & (wait_score.round(10) > 0))
        keep = np.zeros(len(live), bool)
        keep[request[np.argsort(-margin[request].round(10), kind="stable")[:cap]]] = True
        waiting = live[keep]
        stop[live[~keep]] = age[~keep]
        denied += len(request) - len(waiting)
        extra, unused, load = resources(load,len(waiting),min(cap,int((age < 5).sum())))
        congestion += extra
        idle += unused
        if trace:
            ledger.append((now,k,recipients.copy(),waiting.copy(),cap))
        memory[waiting] *= .65
        evidence[live] = 0
        evidence[delivered] = prior.DETAILS + reply

    if (len(waiting) or not np.all((0 <= stop) & (stop <= 5)) or (calls > 2).any()
            or int(calls.sum()) != issued or issued != n // PROFILES[profile]
            or replies.sum() != issued-failed):
        raise ValueError("Unbalanced day")
    path = Path(risk,belief,stop,replies,information,ledger)
    mask = day.scored
    row = dict(n=int(mask.sum()), full_n=n, ticks=int(stop[mask].sum()), full_ticks=int(stop.sum()),
               queries=issued, quota=n//PROFILES[profile], failures=failed, denied=denied,
               scored_queries=int(calls[mask].sum()), immediate=int((stop[mask] == 0).sum()),
               full_immediate=int((stop == 0).sum()), information=round(float(information.sum()),9),
               congestion=round(float(congestion),9), idle=round(float(idle),9))
    return row, path
