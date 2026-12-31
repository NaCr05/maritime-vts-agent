"""One-block causal Transformer for the two AIS endpoints.

Train once with optional CPU PyTorch. Replay uses NumPy on the published parameters.
Each token sees the current and earlier public bulletins, UTC clock, age and,
in the zone arm only, the grid of the last qualifying warm-up position.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from ..belief import data, split
from ..concurrent.data import digest
from ..recurrent import encoder
from ..traffic import prior
from ..traffic.benchmark import write

LENGTH, WIDTH, HEADS = 6, 16, 2
SEED, EPOCHS, BATCH = 8046, 10, 1024
LR, EPS = .003, 1e-5
OUTPUTS = ("slow", "sparse", "next_reports", "next_low", "next_moving")


def _zones(records, day):
    # Both admission rules bind this grid before the first scheduling action.
    ordered = sorted(records, key=lambda r: r.case_id)
    if len(set(r.case_id for r in ordered)) != len(ordered) or not np.array_equal(
            day.arrival, [r.arrival for r in ordered]):
        raise ValueError("Expected one warm-up grid per ordered vessel")
    return [r.zone for r in ordered]


def _indices(vocabulary, zones):
    # Unseen grids use the same zero vector as the no-location experiment.
    lut = {z: i for i, z in enumerate(vocabulary, 1)}
    return np.array([lut.get(z, 0) for z in zones], dtype=np.int64)


def _logits(x, ids, weights):
    """Double-precision inference with strictly zero attention above the diagonal."""
    w = {k: np.asarray(v, dtype=float) for k, v in weights.items()}

    def linear(name, h):
        return h @ w[name + ".weight"].T + w[name + ".bias"]

    def norm(name, h):
        h = h - h.mean(-1, keepdims=True)
        scale = np.sqrt((h*h).mean(-1, keepdims=True) + EPS)
        return h / scale * w[name + ".weight"] + w[name + ".bias"]

    h = linear("token", x) + w["position"] + w["grid.weight"][ids, None, :]
    depth = WIDTH // HEADS
    qkv = linear("qkv", norm("n1", h)).reshape(len(h), LENGTH, 3, HEADS, depth)
    q, k, v = qkv.transpose(2, 0, 3, 1, 4)
    logits = q @ k.swapaxes(-1, -2) / np.sqrt(depth)
    logits[..., np.triu(np.ones((LENGTH, LENGTH), dtype=bool), k=1)] = -np.inf
    mass = np.exp(logits - logits.max(-1, keepdims=True))
    att = mass / mass.sum(-1, keepdims=True)
    context = (att @ v).transpose(0, 2, 1, 3).reshape(h.shape)
    h = h + linear("project", context)
    h = h + linear("ff2", np.maximum(0., linear("ff1", norm("n2", h))))
    return linear("readout", norm("n3", h))


def predict(records, day, params, *, zone=True):
    """Return [case_id order, six public ticks, slow/sparse] risk probabilities."""
    x = encoder.ship_inputs(day)
    if zone:
        ids = _indices(params["grids"], _zones(records, day))
    else:
        ids = np.zeros(len(x), dtype=np.int64)
    arm = params["zone" if zone else "plain"]
    scores = _logits(x, ids, arm["weights"])[..., :2]
    if not np.isfinite(scores).all():
        raise ValueError("Invalid temporal forecasts")
    return np.round(1. / (1. + np.exp(-np.clip(scores, -60, 60))), 7)


def _fit(x, y, ids, n_grids):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.token = nn.Linear(x.shape[-1], WIDTH)
            self.grid = nn.Embedding(n_grids + 1, WIDTH, padding_idx=0)
            self.position = nn.Parameter(torch.randn(LENGTH, WIDTH) * .1)
            self.n1 = nn.LayerNorm(WIDTH, eps=EPS)
            self.qkv = nn.Linear(WIDTH, WIDTH * 3)
            self.project = nn.Linear(WIDTH, WIDTH)
            self.n2 = nn.LayerNorm(WIDTH, eps=EPS)
            self.ff1 = nn.Linear(WIDTH, WIDTH * 2)
            self.ff2 = nn.Linear(WIDTH * 2, WIDTH)
            self.n3 = nn.LayerNorm(WIDTH, eps=EPS)
            self.readout = nn.Linear(WIDTH, len(OUTPUTS))

        def forward(self, tokens, grids):
            h = self.token(tokens) + self.position + self.grid(grids)[:, None, :]
            z = self.qkv(self.n1(h)).reshape(len(h), LENGTH, 3, HEADS, WIDTH // HEADS)
            q, k, v = z.permute(2, 0, 3, 1, 4)
            att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            h = h + self.project(att.transpose(1, 2).reshape_as(h))
            h = h + self.ff2(F.relu(self.ff1(self.n2(h))))
            return self.readout(self.n3(h))

    # Matched initialization and permutation in both arms. The sole intervention
    # is replacing every grid index by the frozen zero embedding in the plain arm.
    torch.manual_seed(SEED)
    model = Network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01)
    a, b = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    grids = torch.from_numpy(ids)
    history = []
    for epoch in range(EPOCHS):
        total = 0.
        for index in torch.randperm(len(x)).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(a[index], grids[index]), b[index])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.)
            optimizer.step()
            total += loss.item() * len(index)
        history.append(total / len(x))
        print("Training BCE", epoch + 1, history[-1], flush=True)
    with torch.no_grad():
        model.eval().double()
        sample = np.linspace(0, len(x)-1, 512, dtype=int)
        reference = model(torch.from_numpy(x[sample]), grids[sample]).numpy()
        weights = {name: p.numpy().tolist() for name, p in model.state_dict().items()}
        output = _logits(x[sample], ids[sample], weights)
        np.testing.assert_allclose(output, reference, atol=1e-10, rtol=0)
    return dict(weights=weights, bce=history,
                max_logit_error=float(np.max(np.abs(output - reference))))


def sources():
    """Training ABI, including all and only the twenty-two fitted panels."""
    inputs = {f"{mode}/{d}.csv": digest(data.DATA / mode / f"{d}.csv")
              for d, mode in product(split.TRAIN, data.MODES)}
    return dict(inputs=inputs, source=digest(__file__), encoder=digest(encoder.__file__),
                signals=digest(prior.__file__), width=WIDTH, heads=HEADS, length=LENGTH,
                outputs=list(OUTPUTS), seed=SEED, epochs=EPOCHS, batch=BATCH, lr=LR)


def train(output):
    if output.exists():
        raise FileExistsError(output)
    import torch

    torch.set_num_threads(1)
    signature = sources()
    features, targets, zones = [], [], []
    for d, mode in product(split.TRAIN, data.MODES):
        records = data.load(d, mode)
        day = prior.prepare(records)
        features.append(encoder.ship_inputs(day))
        targets.append(encoder.labels(records, day))
        zones.extend(_zones(records, day))
    grids = sorted(set(zones))
    ids = _indices(grids, zones)
    x, y = np.concatenate(features), np.concatenate(targets)
    params = dict(signature=signature, torch=str(torch.__version__), grids=grids, n=len(ids))
    for arm, index in (("plain", np.zeros_like(ids)), ("zone", ids)):
        print("Fit", arm, len(ids), flush=True)
        params[arm] = _fit(x, y, index, len(grids))
    if signature != sources():
        raise ValueError("Training inputs changed")
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    train(parser.parse_args().output)
