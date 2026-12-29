"""Learn the grant effect on future resources and the value of that effect."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .queue import HORIZON

RIDGE = 36.
VARIANTS = ("joint", "local_credit", "myopic", "no_resource")
CORE = (0, 1)  # physical tokens and active load
FULL = tuple(range(7))


def features(o, b, resources=True):
    """Only information observable before the current purchase."""
    left = o.tokens - b.rank
    gap = o.period - o.now % o.period
    load = min(8, o.active) / 4
    price = min(2., b.price)
    common = (1., left, gap / 6, load, min(3, o.arrivals), min(3, o.demand),
              b.rank, price, min(1., max(-1., b.raw)), b.wait, b.stop_alert, b.previous,
              o.period == 3, o.now >= 132, left == 1, price * b.wait)
    if not resources:
        return common
    last = o.calls == b.rank + 1
    short = o.waits < o.active
    slack = min(3, o.waits / o.active)
    return (*common, min(3, o.calls - b.rank), last, short, slack, o.waits == 0,
            min(4, o.urgent), (5 - b.tick) / 5, b.tick == 5, b.tick == 4,
            last * load, short * load, short * b.wait, last * gap / 6,
            short * price, last * price, b.tick == 5 and last)


def contrast(trial, columns=FULL):
    """Six pre-decision states under grant minus the matched denial."""
    return tuple(g[j] - d[j] for g, d in zip(trial.granted, trial.denied, strict=True)
                 for j in columns)


def ridge(x, y):
    # Zero-intercept for state differences: identical trajectories imply zero
    # downstream effect. features() supplies a constant for the other fits.
    return np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ y)


@dataclass(frozen=True)
class Dynamics:
    transitions: np.ndarray
    value: np.ndarray
    planning: tuple

    def predict(self, x):
        return np.asarray(x) @ self.transitions


@dataclass(frozen=True)
class Credit:
    own: tuple
    peers: tuple
    full: Dynamics
    reduced: Dynamics
    digest: str

    def parts(self, obs, offer, *, reduced=False):
        x = features(obs, offer)
        own = offer.price + sum(w * v for w, v in zip(self.own, x, strict=True))
        peer = (sum(w * v for w, v in zip(self.peers, x, strict=True))
                if obs.active > 1 else 0.)
        world = self.reduced if reduced else self.full
        z = x[:len(world.planning)] if reduced else x
        future = sum(w * v for w, v in zip(world.planning, z, strict=True))
        # No new vessel can be admitted after the last legal arrival.
        return own, peer, future if obs.now < 137 else 0.

    def policy(self, mode, threshold):
        if mode not in VARIANTS:
            raise ValueError("Unknown credit ablation")

        def dispatch(obs, offers):
            best = total = 0.
            number = 0
            for i, offer in enumerate(offers, 1):
                own, peer, future = self.parts(obs, offer, reduced=mode == "no_resource")
                total += own - threshold
                if mode != "local_credit":
                    total += peer
                if mode in ("joint", "no_resource"):
                    total += future
                if round(total, 8) > best:
                    best, number = round(total, 8), i
            return number
        return dispatch


def fit(rows):
    if not rows or any(len(r.granted) != HORIZON or len(r.denied) != HORIZON for r in rows):
        raise ValueError("No data or incomplete paired horizon")
    x = np.asarray([features(r.observation, r.offer) for r in rows], dtype=float)
    own = ridge(x, np.array([r.own - r.offer.price for r in rows]))
    peers = np.array([r.observation.active > 1 for r in rows])
    peer = ridge(x[peers], np.array([r.peers for r in rows])[peers])
    later = np.array([r.later for r in rows])
    digest = sha256()

    def freeze(a):
        a = np.round(a, 10)
        if not np.isfinite(a).all():
            raise ValueError("Non-finite coefficient")
        digest.update(np.asarray(a, dtype="<f8").tobytes())
        return a

    def build(indices):
        design = x if indices == FULL else x[:, :len(features(rows[0].observation, rows[0].offer, False))]
        changes = np.asarray([contrast(r, indices) for r in rows], dtype=float)
        # Regress the later cohort's realized savings on measured changes.
        # Compose with predicted changes for deployment. Never insert the
        # measured future state into the live dispatch function.
        transitions = freeze(ridge(design, changes))
        value = freeze(ridge(changes, later))
        return Dynamics(transitions, value, tuple(float(v) for v in freeze(transitions @ value)))

    personal, active = (tuple(map(float, freeze(a))) for a in (own, peer))
    full, reduced = build(FULL), build(CORE)
    return Credit(personal, active, full, reduced, digest.hexdigest())


def diagnostics(model, rows):
    """Common support for dynamics, peer credit and total return errors."""
    if not rows:
        raise ValueError("No matched decisions")
    x = np.asarray([features(r.observation, r.offer) for r in rows])
    actual = np.asarray([contrast(r) for r in rows]).reshape(-1, HORIZON, len(FULL))
    parts = np.asarray([model.parts(r.observation, r.offer) for r in rows])
    truth = np.asarray([(r.own, r.peers, r.later) for r in rows])

    def mae(a):
        return float(np.abs(a).mean())

    err = model.full.predict(x).reshape(actual.shape) - actual
    total = truth.sum(axis=1)
    core = model.reduced
    simple = core.predict(x[:, :len(core.planning)]).reshape(-1, HORIZON, len(CORE))
    return dict(events=len(rows), peer_changes=int(np.count_nonzero(truth[:, 1])),
                future_changes=int(np.count_nonzero(truth[:, 2])),
                balance_mae=mae(err[:, :, 2]), wait_mae=mae(err[:, :, 3]),
                urgent_mae=mae(err[:, :, 4]), load_mae=mae(err[:, :, 1]),
                bucket_mae=mae(err[:, :, 0]), zero_wait_mae=mae(actual[:, :, 3]),
                zero_balance_mae=mae(actual[:, :, 2]), simple_load_mae=mae(simple[:, :, 1] - actual[:, :, 1]),
                joint_mae=mae(parts.sum(axis=1) - total), own_mae=mae(parts[:, 0] - total),
                peer_mae=mae(parts[:, 1] - truth[:, 1]), future_mae=mae(parts[:, 2] - truth[:, 2]))
