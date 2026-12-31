"""Risk estimators trained exclusively on terminal observations of development replays."""
import numpy as np

from ..nprank import rank
from ..scheduling import recall
from ..traffic import prior

GROUP_RATE, STEPS = .8, 64
# A context is observable on the vessel's own clock, without a traffic-mode flag.
HEAVY = 144


def logit(p):
    x = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(x) - np.log1p(-x)


def entropy(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1-p) * np.log1p(-p))


def observation_law(days, task):
    """Training-only P(paid reply | public history, future event).

    Back off to an age-specific distribution with a small symmetric prior.
    Test-time information gain integrates all nine possible replies.
    """
    counts = np.zeros((6 * prior.HISTORY, 2, prior.DETAILS))
    for d in days:
        np.add.at(counts, (d.observed // prior.KINDS, d.labels[task][:, None].astype(int),
                           d.detail - 1), 1)
    base = counts.reshape(6, prior.HISTORY, 2, prior.DETAILS).sum(1) + 1
    pseudo = 32 * base / base.sum(2, keepdims=True)
    smooth = counts + np.repeat(pseudo, prior.HISTORY, axis=0)
    return smooth / smooth.sum(2, keepdims=True)


class Filter:
    """Approximate posterior over the hidden terminal event given revealed evidence."""

    def __init__(self, law):
        probs = np.asarray(law, float)
        if (probs.shape != (6*prior.HISTORY, 2, prior.DETAILS) or not np.all(probs > 0)
                or not np.allclose(probs.sum(2), 1., rtol=0, atol=1e-8)):
            raise ValueError("Invalid likelihoods")
        self.log_ratio = np.log(probs[:, 1] / probs[:, 0])
        # Integrate before buying. Gain includes the 15% fault probability.
        p = np.linspace(0, 1, 201)[None, :, None]
        total = (1-p)*probs[:, None, 0] + p*probs[:, None, 1]
        posterior = p * probs[:, None, 1] / total
        self.gain = .85 * np.maximum(0., entropy(p[:, :, 0]) -
                                     (total * entropy(posterior)).sum(2))

    def expected(self, state, p):
        return self.gain[state, np.rint(200*p).astype(int)]


def context(day, stop):
    """Routing strata use arrival load and decision age."""
    dense = np.bincount(day.arrival)[day.arrival] >= HEAVY
    return 2*dense.astype(int) + (stop > 0)


def design(panel, path):
    x = rank.features(panel, path)
    p = path.belief
    age = path.stop
    q = logit(p)
    return np.column_stack((x, p, q, entropy(p), np.eye(6)[age] * q[:, None],
                            context(panel.day, age) >= 2, path.replies, path.information))


def mix(losses, weights):
    """Exponentiated ascent on the simplex, with a uniform exploration floor."""
    log_mass = np.log(weights) + GROUP_RATE * losses
    m = np.exp(log_mass - log_mass.max())
    return .98 * m / m.sum() + .02 / len(m)


def fit(x, labels, strata, robust):
    """Logit residual with matched architecture and optimization for ERM and Group DRO."""
    _, group = np.unique(strata, return_inverse=True)
    sizes = np.bincount(group)
    if len(x) != len(labels) or len(labels) != len(group) or not len(sizes):
        raise ValueError("Bad training support")
    center, scale = x.mean(0), x.std(0).clip(.1)
    center[0], scale[0] = 0, 1
    design = (x - center) / scale
    y = labels.astype(float)
    weights = np.full(len(sizes), 1./len(sizes)) if robust else sizes / len(y)
    w = np.zeros(x.shape[1])
    m, v = w.copy(), w.copy()
    history = []
    for i in range(1, STEPS+1):
        z = x[:, 1] + design @ w
        loss = np.logaddexp(0., z) - y*z
        avg = np.bincount(group, loss) / sizes
        if robust:
            weights = mix(avg, weights)
        g = design.T @ ((rank.sigmoid(z)-y) * (weights/sizes)[group]) + .003*w
        m = .9*m + .1*g
        v = .99*v + .01*g*g
        w -= .01 * m/(1-.9**i) / (np.sqrt(v/(1-.99**i)) + 1.e-8)
        history.append([float(avg @ weights), float(max(avg))])
    return dict(center=center.tolist(), scale=scale.tolist(), weights=w.tolist(),
                group_size=sizes.tolist(), mass=weights.tolist(), history=history)


def boundary(scores, y, new):
    """The two new static controls use the same margin as the adaptive rule."""
    limits = {}
    for name, mask in (("new", new), ("background", ~new)):
        pos = np.sort(scores[y & mask])
        k = rank.order_index(len(pos), .08, .025)
        limits[name] = dict(n=len(pos), index=k, cutoff=float(pos[k-1]) if k else 0.)
    cut = min(v["cutoff"] for v in limits.values())
    return dict(threshold=cut, limits=limits, counts=recall.fixed(scores, y, new, cut))


def adaptive(scores, y, new, states):
    """Conditional thresholds estimated once from calibration, routed at decision time.

    Small cells have an additional pooled cap to guard against optimistic quantiles.
    """
    global_cut = boundary(scores, y, new)["threshold"]
    rules = []
    for code in range(4):
        select = states == code
        positive = np.sort(scores[y & select])
        if not len(positive):
            rules.append(dict(n=0, threshold=global_cut, limits=[]))
            continue
        pooled = positive[max(0, rank.order_index(len(positive), .08, .025)-1)]
        limits = []
        thresholds = []
        for population in (new, ~new):
            pos = np.sort(scores[y & select & population])
            n = len(pos)
            k = rank.order_index(n, .08, .025) if n else 0
            limit = float(pos[k-1]) if k else float(min(global_cut, pooled))
            limits.append(dict(n=n, index=k, cutoff=limit))
            thresholds.append(limit)
        rules.append(dict(n=len(positive), limits=limits, threshold=min(thresholds)))
    return rules


def classify(panel, task, path, heads, arm):
    if arm == "legacy":
        x = rank.features(panel, path)
    else:
        x = design(panel, path)
    spec = heads[arm if arm in ("legacy", "erm") else "dro"]
    scores = rank.predict(x, spec["model"]).round(8)
    if arm in ("legacy", "erm", "dro"):
        cut = spec["rule"]["threshold"]
    else:
        cut = np.array([r["threshold"] for r in heads["adaptive"]])[context(panel.day, path.stop)]
    return scores, scores >= cut
