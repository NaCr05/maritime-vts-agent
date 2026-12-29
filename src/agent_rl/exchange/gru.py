"""Many-to-one GRU with full backpropagation through time and Adam, in NumPy.

Each sample starts at zero state. The update gate retains the previous state,
and the reset gate acts before the candidate's recurrent projection.
"""
from hashlib import sha256

import numpy as np


def _array(data, ndim, name):
    a = np.asarray(data)
    if a.ndim != ndim or not all(a.shape) or a.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be a nonempty real {ndim}D array")
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


def _init(features, hidden, outputs, rng):
    def matrix(n, m):
        return rng.standard_normal((n, m)) / np.sqrt(n)

    # A small initial preference for retention helps at the first few updates.
    return dict(x=matrix(features, 3 * hidden), gates=matrix(hidden, 2 * hidden),
                candidate=matrix(hidden, hidden), bias=np.r_[np.ones(hidden), np.zeros(2 * hidden)],
                out=matrix(hidden, outputs), offset=np.zeros(outputs))


def _sigmoid(x):
    return .5 + .5 * np.tanh(.5 * x)


def _transition(p, projected, h):
    width = h.shape[1]
    gates = _sigmoid(projected[:, :2 * width] + h @ p["gates"])
    z, r = gates[:, :width], gates[:, width:]
    candidate = np.tanh(projected[:, 2 * width:] + (r * h) @ p["candidate"])
    return z * h + (1 - z) * candidate, (h, z, r, candidate)


def _loss_and_grad(p, x, y, binary):
    """Mean loss over the batch and output coordinates, with its exact gradients."""
    n, steps, features = x.shape
    width = p["out"].shape[0]
    h = np.zeros((n, width))
    trace = []
    # Fuse input projections across all steps in a minibatch.
    flat = x.reshape(-1, features)
    projected = (flat @ p["x"] + p["bias"]).reshape(n, steps, 3 * width)
    for t in range(steps):
        h, cache = _transition(p, projected[:, t], h)
        trace.append(cache)

    logits = h @ p["out"] + p["offset"]
    if binary:
        loss = np.mean(np.logaddexp(0., logits) - y * logits)
        d = (_sigmoid(logits) - y) / y.size
    else:
        loss = np.mean((logits - y) ** 2)
        d = 2 * (logits - y) / y.size

    grad = dict(out=h.T @ d, offset=d.sum(axis=0), gates=np.zeros_like(p["gates"]),
                candidate=np.zeros_like(p["candidate"]))
    dh = d @ p["out"].T
    # The gate activations contain everything needed from the forward pass.
    # Reuse the projection buffer for preactivation gradients.
    for t in reversed(range(steps)):
        prev, z, r, candidate = trace[t]
        dc = dh * (1 - z) * (1 - candidate ** 2)
        drh = dc @ p["candidate"].T
        dg = projected[:, t, :2 * width]
        dg[:, :width] = dh * (prev - candidate) * z * (1 - z)
        dg[:, width:] = drh * prev * r * (1 - r)
        projected[:, t, 2 * width:] = dc
        grad["candidate"] += (r * prev).T @ dc
        grad["gates"] += prev.T @ dg
        dh = dh * z + drh * r + dg @ p["gates"].T
    grad["x"] = flat.T @ projected.reshape(-1, 3 * width)
    grad["bias"] = projected.sum(axis=(0, 1))
    return loss, grad


class Model:
    """Frozen weights shared by batch prediction and incremental inference."""

    def __init__(self, weights, binary):
        self._p, self.binary = weights, binary
        self.hidden = weights["out"].shape[0]
        stamp = sha256(b"gru-v1/bce" if binary else b"gru-v1/mse")
        for key, v in sorted(weights.items()):
            v.flags.writeable = False
            stamp.update(f"{key}{v.shape}".encode())
            stamp.update(np.asarray(v, dtype="<f8").tobytes())
        self.digest = stamp.hexdigest()

    def step(self, x, h):
        """Advance one tick for each row of a [batch, hidden] state."""
        x, h = _array(x, 2, "x"), _array(h, 2, "h")
        if x.shape[1] != self._p["x"].shape[0] or h.shape != (len(x), self.hidden):
            raise ValueError("Input and state dimensions must match the batch and model")
        return _transition(self._p, x @ self._p["x"] + self._p["bias"], h)[0]

    def readout(self, h):
        h = _array(h, 2, "h")
        if h.shape[1] != self.hidden:
            raise ValueError("Wrong hidden dimension")
        logits = h @ self._p["out"] + self._p["offset"]
        return _sigmoid(logits) if self.binary else logits

    def predict(self, x):
        """Predict from [batch, time, features] without carrying state across calls."""
        x = _array(x, 3, "x")
        if x.shape[2] != self._p["x"].shape[0]:
            raise ValueError("Wrong feature dimension")
        h = np.zeros((len(x), self.hidden))
        for t in range(x.shape[1]):
            h = _transition(self._p, x[:, t] @ self._p["x"] + self._p["bias"], h)[0]
        return self.readout(h)


def fit(x, y, seed, *, epochs=10, hidden=16, binary=False):
    """Fit [N,T,F] -> [N,O] with independent BCE heads or linear MSE outputs."""
    x, y = _array(x, 3, "x"), _array(y, 2, "y")
    if len(x) != len(y):
        raise ValueError("Training inputs and targets must have matching batch sizes")
    for name, value, minimum in (("epochs", epochs, 1), ("hidden", hidden, 1), ("seed", seed, 0)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not isinstance(binary, (bool, np.bool_)) or binary and ((y < 0) | (y > 1)).any():
        raise ValueError("binary must be boolean and BCE targets must lie in [0, 1]")

    rng = np.random.default_rng(seed)
    p = _init(x.shape[2], int(hidden), y.shape[1], rng)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(a) for k, a in p.items()}
    batch = min(256, max(16, len(x) // 8))
    step = 0
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for _ in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch):
                ix = order[start:start + batch]
                _, grad = _loss_and_grad(p, x[ix], y[ix], binary)
                # Global norm clipping before the Adam moment updates.
                norm = np.sqrt(sum(np.square(g).sum() for g in grad.values()))
                if not np.isfinite(norm):
                    raise FloatingPointError("Non-finite GRU gradient")
                scale = 1 / max(1., norm)
                step += 1
                for k, a in p.items():
                    g = scale * grad[k]
                    m[k] = .9 * m[k] + .1 * g
                    v[k] = .999 * v[k] + .001 * g ** 2
                    first = m[k] / (1 - .9 ** step)
                    second = v[k] / (1 - .999 ** step)
                    a -= .01 * first / (np.sqrt(second) + 1e-8)
    # Store the actual inference coefficients at the signature precision.
    # This removes low-bit BLAS noise before hashing or making decisions.
    return Model({k: np.round(v, 7) + 0. for k, v in p.items()}, binary)
