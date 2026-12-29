"""Train shared causal GRUs for vessel dynamics and desk arrival pressure."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from ..exchange import gru
from ..traffic import data as historical, prior

SEED = 4021
LOOKBACK = 12


@dataclass(frozen=True)
class Panel:
    day: prior.Day
    forecasts: np.ndarray
    pressure: np.ndarray


def ship_inputs(day):
    # The final trit is this tick's public bulletin. No paid channel or label.
    age = np.arange(6)
    signal = (day.observed // prior.KINDS) % 3
    phase = (day.arrival[:, None] + age) * (2 * np.pi / 144)
    return np.concatenate((np.eye(3)[signal], np.sin(phase)[:, :, None],
                           np.cos(phase)[:, :, None], (age + np.zeros_like(phase))[:, :, None] / 5), 2)


def labels(records, day):
    # Used only during development. The auxiliary targets refer to the next
    # ten minutes, including the first outcome block at the last decision.
    minutes = "".join(r.minutes for r in sorted(records, key=lambda r: r.case_id))
    blocks = np.frombuffer(minutes.encode("ascii"), dtype="u1").reshape(-1, 8, 10)[:, 1:7]
    reports = (blocks != ord(".")).mean(axis=2)
    low_speed = (blocks == ord("0")).mean(axis=2)
    moving = (blocks >= ord("3")).mean(axis=2)
    return np.stack([np.broadcast_to(day.labels[k][:, None], reports.shape)
                     for k in ("slow", "sparse")] + [reports, low_speed, moving], axis=2)


def arrivals(day):
    clock = np.arange(144)
    count = np.bincount(day.arrival, minlength=144) / 128
    x = np.column_stack((count, np.sin(clock * np.pi / 72), np.cos(clock * np.pi / 72)))
    past = np.pad(x, ((LOOKBACK - 1, 0), (0, 0)))
    return np.stack([past[t:t + LOOKBACK] for t in clock]), count


def _sequence(weights, x, y=None):
    """Many-to-many forward pass and optional exact BCE gradient."""
    batch, length, _ = x.shape
    width = weights["out"].shape[0]
    h = np.zeros((batch, width))
    projected = x @ weights["x"] + weights["bias"]
    hidden, cache = [], []
    for t in range(length):
        h, item = gru._transition(weights, projected[:, t], h)
        hidden.append(h)
        cache.append(item)
    hidden = np.stack(hidden, axis=1)
    logits = hidden @ weights["out"] + weights["offset"]
    pred = gru._sigmoid(logits)
    if y is None:
        return pred
    loss = np.mean(np.logaddexp(0., logits) - y * logits)
    d = (pred - y) / y.size
    g = {k: np.zeros_like(v) for k, v in weights.items()}
    g["out"] = hidden.reshape(-1, width).T @ d.reshape(-1, y.shape[-1])
    g["offset"] = d.sum((0, 1))
    dh = np.zeros_like(h)
    for t in reversed(range(length)):
        prev, z, r, cand = cache[t]
        dh += d[:, t] @ weights["out"].T
        dc = dh * (1 - z) * (1 - cand ** 2)
        drh = dc @ weights["candidate"].T
        dg = np.hstack((dh * (prev - cand) * z * (1 - z), drh * prev * r * (1 - r)))
        dx = np.hstack((dg, dc))
        g["candidate"] += (r * prev).T @ dc
        g["gates"] += prev.T @ dg
        g["bias"] += dx.sum(axis=0)
        g["x"] += x[:, t].T @ dx
        dh = dh * z + drh * r + dg @ weights["gates"].T
    return loss, g


def fit_ship(x, y, epochs=12):
    rng = np.random.default_rng(SEED)
    p = gru._init(x.shape[-1], 16, y.shape[-1], rng)
    first = {k: np.zeros_like(v) for k, v in p.items()}
    second = {k: np.zeros_like(v) for k, v in p.items()}
    step, losses = 0, []
    for _ in range(epochs):
        order = rng.permutation(len(x))
        total = 0.
        for start in range(0, len(x), 512):
            ids = order[start:start + 512]
            loss, g = _sequence(p, x[ids], y[ids])
            total += loss * len(ids)
            step += 1
            for k in p:
                first[k] = .9 * first[k] + .1 * g[k]
                second[k] = .999 * second[k] + .001 * g[k] ** 2
                p[k] -= .008 * first[k] / (1 - .9 ** step) / (
                    np.sqrt(second[k] / (1 - .999 ** step)) + 1e-8)
        losses.append(round(total / len(x), 9))
    return {k: v.round(8) for k, v in p.items()}, losses


def fit():
    x, y, a, b = [], [], [], []
    for date in historical.TRAIN:
        records = historical.load(date)
        day = prior.prepare(records)
        x.append(ship_inputs(day))
        y.append(labels(records, day))
        windows, count = arrivals(day)
        a.append(windows[7:138])
        b.append(count[8:139, None])
    ship, losses = fit_ship(np.concatenate(x), np.concatenate(y))
    future = gru.fit(np.concatenate(a), np.concatenate(b), SEED + 1, epochs=20, hidden=8)
    return dict(ship={k: v.tolist() for k, v in ship.items()},
                fleet={k: v.tolist() for k, v in future._p.items()}, losses=losses)


def encode(day, model):
    ship, fleet = ({k: np.asarray(v) for k, v in model[key].items()} for key in ("ship", "fleet"))
    forecasts = _sequence(ship, ship_inputs(day))
    pressure = gru.Model(fleet, False).predict(arrivals(day)[0]).ravel().clip(0, 2)
    return Panel(day, forecasts, pressure)


if __name__ == "__main__":
    import sys

    with Path(sys.argv[1]).open("x", encoding="utf-8", newline="") as f:
        print(json.dumps(fit(), sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
