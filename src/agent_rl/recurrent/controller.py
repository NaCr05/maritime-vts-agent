"""Query, request a watch slot and stop using causal vessel and fleet memory."""
import numpy as np

from ..traffic import policy

HIDDEN = 8
LOCAL = policy.WIDTH + 5
DESK = 18
WIDTH = LOCAL + HIDDEN


def initial(seed, offset):
    rng = np.random.default_rng(seed)
    actor = np.zeros((3, WIDTH))
    actor[1:, 0] = offset
    memory = rng.normal(scale=.15, size=(DESK + HIDDEN, HIDDEN))
    memory[DESK:] += .55 * np.eye(HIDDEN)
    return actor, memory


def prefix(table, plain, evidence, forecast, task):
    """Use the GRU for the free prefix and a conditional paid odds correction."""
    result = table[plain + evidence]
    old = result[:, 0].clip(1e-8, 1 - 1e-8)
    free = table[plain, 0].clip(1e-8, 1 - 1e-8)
    pred = forecast[:, int(task == "sparse")]
    # A shrinkage mixture limits the effect of an overconfident neural estimate.
    raw = .75 * pred + .25 * free
    odds = (old / (1 - old)) * (1 - free) / free
    p = (raw * odds) / (1 - raw + raw * odds)
    result[:, 0] = p
    stop = np.minimum(4 * p, 1 - p)
    result[:, 2] = np.minimum(stop, result[:, 1])
    # Add a prefix-risk adjustment to the existing supervised soft rank.
    result[:, 3] += .4 * stop
    return result


def state(view, forecast, pressure):
    return np.r_[policy.critic_state(view), pressure, forecast[:, 2].mean(), forecast[:, 3].mean()]


def features(view, forecast, hidden):
    return np.column_stack((policy.features(view), forecast,
                            (view.estimates[:, 2:3] + .2) * hidden))


def allocate(view, x, actor, rng):
    k = view.grants
    if k == 0:
        return np.empty(0, dtype=int), np.zeros(WIDTH)
    ids = np.flatnonzero(view.calls < 2)
    if len(ids) < k:
        raise ValueError("Insufficient service candidates")
    score = view.estimates[ids, 3] + x[ids] @ actor[0]
    if rng is None or k == len(ids):
        return ids[np.argsort(-score, kind="stable")[:k]], np.zeros(WIDTH)
    order = np.argsort(-(score + rng.gumbel(size=len(ids))), kind="stable")[:k]
    return ids[order], policy.pl_score(score, order) @ x[ids]


def decide(view, x, actor, pressure, rng):
    p, cont = view.estimates[:, :2].T
    stop = np.minimum(4 * p, 1 - p)
    projected = min(view.cap, int((stop > cont).sum()))
    price = .04 * projected / 144 + .015 * view.load - .003 + .01 * pressure
    wait = (stop - cont - price) / .07 + x @ actor[1]
    alarm = (p - .20) / .025 + x @ actor[2]
    grad = np.zeros((2, WIDTH))
    if rng is None:
        request = (wait > 0) & (view.age < 5)
        alert = alarm > 0
    else:
        pw = np.where(view.age < 5, 1 / (1 + np.exp(-wait)), 0.)
        pa = 1 / (1 + np.exp(-alarm))
        request = rng.random(len(p)) < pw
        alert = rng.random(len(p)) < pa
        grad[0] = (request - pw) @ x
    ids = np.flatnonzero(request)
    keep = request.copy()
    # The projection uses a fixed, shared prior, not a trained logit.
    if len(ids) > view.cap:
        keep[ids[np.argsort((cont - stop)[ids], kind="stable")[view.cap:]]] = False
    if rng is not None:
        grad[1] = ((alert - pa) * ~keep) @ x
    return keep, alert & ~keep, grad, int(request.sum() - keep.sum())


def bptt(inputs, hidden, memory, upstream):
    """Differentiate all desk recurrent kernels, resetting at each UTC boundary."""
    g = np.zeros_like(memory)
    back = np.zeros(HIDDEN)
    for i in reversed(range(len(inputs))):
        if not inputs[i, 0]:
            continue  # no decision, identity state transition
        d = (upstream[i] + back) * (1 - hidden[i] ** 2)
        g += inputs[i, :, None] * d
        back = d @ memory[DESK:].T
    return g
