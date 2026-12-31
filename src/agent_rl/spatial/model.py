"""Public spatial cross-attention followed by causal temporal self-attention.

The two spatial variants see leave-one-out cell summaries, grouped at the
actual UTC tick. The full model additionally receives fixed pre-admission
coverage features. No scheduling choice affects these free public inputs.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..belief import data, split
from ..concurrent.data import digest
from ..recurrent import encoder
from ..traffic import prior
from ..traffic.benchmark import write
from ..utility import temporal

LENGTH, WIDTH, HEADS = temporal.LENGTH, temporal.WIDTH, temporal.HEADS
SEED, BATCH, EPOCHS = temporal.SEED, temporal.BATCH, temporal.EPOCHS
LR, EPS, OUTPUTS = temporal.LR, temporal.EPS, temporal.OUTPUTS
DEPTH = WIDTH // HEADS
OFFSETS = ((0, 0), (4, 0), (-4, 0), (0, 4), (0, -4))
PEER_WIDTH, LOCAL_WIDTH = 11, 8


def peer_cells(zones, arrival, x):
    """[Vessel, age, cell, feature]. Empty cells have exactly zero mass.

    A cell is named by its four-degree southwest corner (e.g. N36W076).
    Aggregate each live public stream once per UTC tick, regardless of
    terminal actions. No future admission or post-horizon bulletin is used.
    """
    ticks = arrival[:, None] + np.arange(LENGTH)
    pos = [(int(z[1:3]), -int(z[4:])) for z in zones]
    lut = {z: i for i, z in enumerate(sorted(set(pos)), 1)}
    ids = np.array([lut[z] for z in pos])
    # A transition at admission has no predecessor, hence contributes zero.
    silent = x[..., 0]
    change = np.diff(silent, axis=1, prepend=silent[:, :1])
    current = np.stack((np.ones_like(silent), silent, x[..., 1], x[..., 2],
                        change > 0, change < 0, x[..., 5] == 0,
                        np.broadcast_to(np.arange(LENGTH), silent.shape)), axis=-1)
    totals = np.zeros((len(lut)+1, 144, current.shape[-1]))
    np.add.at(totals, (ids[:, None], ticks), current)
    result = np.zeros((*ticks.shape, len(OFFSETS), PEER_WIDTH))
    for k, (dy, dx) in enumerate(OFFSETS):
        neighbour = np.array([lut.get((y+dy, x0+dx), 0) for y, x0 in pos])
        values = totals[neighbour[:, None], ticks]
        if k == 0:
            values -= current
        count = values[..., 0]
        slot = result[:, :, k]
        slot[..., 0] = np.log1p(count) / np.log(65.)
        slot[..., 1:8] = values[..., 1:] / np.maximum(count, 1)[..., None]
        slot[..., 7] /= LENGTH-1
        slot[..., 8:] = (count > 0)[..., None] * np.array([dy/4, dx/4, k == 0])
    return result


def _local(local, n):
    x = np.asarray(local, dtype=float)
    if x.shape != (n, LOCAL_WIDTH) or not np.isfinite(x).all():
        raise ValueError("One finite local descriptor per vessel required")
    return x


def _logits(x, ids, peers, local, weights):
    """Reproduce training operations in NumPy only, with float64 accumulators."""
    w = {k: np.asarray(v, dtype=float) for k, v in weights.items()}

    def linear(name, h):
        return h @ w[name + ".weight"].T + w.get(name + ".bias", 0.)

    def norm(name, h):
        h = h - h.mean(-1, keepdims=True)
        scale = np.sqrt((h*h).mean(-1, keepdims=True) + EPS)
        return h / scale * w[name + ".weight"] + w[name + ".bias"]

    def softmax(logits):
        mass = np.exp(logits - logits.max(-1, keepdims=True))
        return mass / mass.sum(-1, keepdims=True)

    h = linear("token", x) + w["position"] + w["grid.weight"][ids, None, :]
    if local is not None:
        h += linear("local", local)[:, None, :]
    if peers is not None:
        q = linear("query", norm("spatial_norm", h)).reshape(*h.shape[:2], HEADS, DEPTH)
        kv = linear("pairs", peers).reshape(*peers.shape[:3], 2, HEADS, DEPTH)
        k, v = kv.transpose(3, 0, 1, 4, 2, 5)
        scores = np.einsum("nthd,nthsd->nths", q, k) / np.sqrt(DEPTH)
        scores = np.where(peers[:, :, None, :, 0] > 0, scores, -np.inf)
        # One always-available null key and zero value make empty neighborhoods safe.
        weights = softmax(np.concatenate((np.zeros_like(scores[..., :1]), scores), -1))
        pooled = np.einsum("nths,nthsd->nthd", weights[..., 1:], v)
        h += linear("mix", pooled.reshape(h.shape))
    qkv = linear("qkv", norm("n1", h)).reshape(len(h), LENGTH, 3, HEADS, DEPTH)
    q, k, v = qkv.transpose(2, 0, 3, 1, 4)
    logits = q @ k.swapaxes(-1, -2) / np.sqrt(DEPTH)
    logits[..., np.triu(np.ones((LENGTH, LENGTH), dtype=bool), k=1)] = -np.inf
    history = (softmax(logits) @ v).transpose(0, 2, 1, 3).reshape(h.shape)
    h += linear("project", history)
    h += linear("ff2", np.maximum(0., linear("ff1", norm("n2", h))))
    return linear("readout", norm("n3", h))


def predict(records, day, params, *, spatial=True, local=None):
    """Return unrounded [case_id order, six ticks, slow/sparse] probabilities."""
    if local is not None and not spatial:
        raise ValueError("Local coverage belongs to the full spatial arm")
    zones = temporal._zones(records, day)
    ids = temporal._indices(params["grids"], zones)
    x = encoder.ship_inputs(day)
    peers = peer_cells(zones, day.arrival, x) if spatial else None
    arm = "peer" if spatial else "temporal"
    if local is not None:
        local = _local(local, len(records))
        arm = "full"
    logits = _logits(x, ids, peers, local, params[arm]["weights"])[..., :2]
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite spatial forecasts")
    return 1. / (1. + np.exp(-np.clip(logits, -60, 60)))


def _fit(x, y, ids, n_grids, peers=None, local=None):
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
            self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
            self.project = nn.Linear(WIDTH, WIDTH)
            self.n2 = nn.LayerNorm(WIDTH, eps=EPS)
            self.ff1 = nn.Linear(WIDTH, WIDTH * 2)
            self.ff2 = nn.Linear(WIDTH * 2, WIDTH)
            self.n3 = nn.LayerNorm(WIDTH, eps=EPS)
            self.readout = nn.Linear(WIDTH, len(OUTPUTS))
            self.spatial_norm = nn.LayerNorm(WIDTH, eps=EPS)
            self.query = nn.Linear(WIDTH, WIDTH)
            self.pairs = nn.Linear(PEER_WIDTH, 2*WIDTH, bias=False)
            self.mix = nn.Linear(WIDTH, WIDTH, bias=False)
            self.local = nn.Linear(LOCAL_WIDTH, WIDTH, bias=False)

        def forward(self, tokens, grids, cells, coverage):
            h = self.token(tokens) + self.position + self.grid(grids)[:, None, :]
            if coverage is not None:
                h = h + self.local(coverage)[:, None, :]
            if cells is not None:
                q = self.query(self.spatial_norm(h)).reshape(len(h), LENGTH, HEADS, DEPTH)
                kv = self.pairs(cells).reshape(len(h), LENGTH, len(OFFSETS), 2, HEADS, DEPTH)
                k, v = kv.permute(3, 0, 1, 4, 2, 5)
                scores = torch.einsum("nthd,nthsd->nths", q, k) / DEPTH**.5
                scores = scores.masked_fill(cells[:, :, None, :, 0] <= 0, -torch.inf)
                a = F.softmax(F.pad(scores, (1, 0)), dim=-1)
                pooled = torch.einsum("nths,nthsd->nthd", a[..., 1:], v)
                h = h + self.mix(pooled.reshape_as(h))
            z = self.qkv(self.n1(h)).reshape(len(h), LENGTH, 3, HEADS, DEPTH)
            q, k, v = z.permute(2, 0, 3, 1, 4)
            att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            h = h + self.project(att.transpose(1, 2).reshape_as(h))
            h = h + self.ff2(F.relu(self.ff1(self.n2(h))))
            return self.readout(self.n3(h))

    # All arms initialize the same parameter set. They differ in visible inputs.
    torch.manual_seed(SEED)
    net = Network()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.01)
    a, b = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    cells = None if peers is None else torch.tensor(peers, dtype=torch.float32)
    extra = None if local is None else torch.tensor(local, dtype=torch.float32)
    grids = torch.from_numpy(ids)
    history = []
    for epoch in range(EPOCHS):
        total = 0.
        for index in torch.randperm(len(x)).split(BATCH):
            opt.zero_grad(set_to_none=True)
            output = net(a[index], grids[index], None if cells is None else cells[index],
                         None if extra is None else extra[index])
            loss = F.binary_cross_entropy_with_logits(output, b[index])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.)
            opt.step()
            total += loss.item() * len(index)
        history.append(total / len(x))
        print("Training BCE", epoch+1, history[-1], flush=True)
    with torch.no_grad():
        net.eval().double()
        sample = np.linspace(0, len(x)-1, 512, dtype=int)
        p = None if peers is None else peers[sample]
        e = None if local is None else local[sample]
        reference = net(torch.from_numpy(x[sample]), grids[sample],
                        None if p is None else torch.from_numpy(p),
                        None if e is None else torch.from_numpy(e)).numpy()
        weights = {name: t.numpy().tolist() for name, t in net.state_dict().items()}
        output = _logits(x[sample], ids[sample], p, e, weights)
        np.testing.assert_allclose(output, reference, atol=1e-10, rtol=0)
    return dict(weights=weights, bce=history,
                max_logit_error=float(np.max(np.abs(output - reference))))


def _base_sources():
    inputs = {f"day/{d}.csv": digest(data.DATA/"day"/f"{d}.csv") for d in split.TRAIN}
    return dict(inputs=inputs, source=digest(__file__), encoder=digest(encoder.__file__),
                signals=digest(prior.__file__), temporal=digest(temporal.__file__),
                width=WIDTH, heads=HEADS, length=LENGTH, outputs=list(OUTPUTS),
                seed=SEED, epochs=EPOCHS, batch=BATCH, lr=LR)


def sources():
    from . import context
    return dict(_base_sources(), coverage=context.sources(), context=digest(context.__file__))


def train(output, stage="all", checkpoint=None):
    """Allow the two public baselines to run before local extraction finishes."""
    if output.exists():
        raise FileExistsError(output)
    if stage not in ("all", "base", "full") or (stage == "full") != (checkpoint is not None):
        raise ValueError("Only the full stage requires a base checkpoint")
    import torch

    torch.set_num_threads(1)
    signature = _base_sources if stage == "base" else sources
    stamp = signature()
    features, targets, zones, cells, local = [], [], [], [], []
    for d in split.TRAIN:
        records = data.load(d, "day")
        day = prior.prepare(records)
        z = temporal._zones(records, day)
        x = encoder.ship_inputs(day)
        features.append(x)
        targets.append(encoder.labels(records, day))
        zones.extend(z)
        cells.append(peer_cells(z, day.arrival, x))
        if stage != "base":
            from . import context
            local.append(_local(context.features(records, day), len(records)))
    grids = sorted(set(zones))
    ids = temporal._indices(grids, zones)
    x, y, peers = np.concatenate(features), np.concatenate(targets), np.concatenate(cells)
    meta = dict(torch=str(torch.__version__), grids=grids, n=len(ids))
    params = dict(signature=stamp, **meta)
    if stage == "full":
        base = json.loads(checkpoint.read_text(encoding="utf-8"))
        if base.pop("signature") != _base_sources() or any(base.pop(k) != v for k, v in meta.items()):
            raise ValueError("Different public checkpoint")
        if set(base) != {"temporal", "peer"}:
            raise ValueError("Missing public baseline")
        params.update(base)
    else:
        for name, p in (("temporal", None), ("peer", peers)):
            print("Fit", name, len(ids), flush=True)
            params[name] = _fit(x, y, ids, len(grids), p)
    if stage != "base":
        print("Fit full", len(ids), flush=True)
        params["full"] = _fit(x, y, ids, len(grids), peers, np.concatenate(local))
    if stamp != signature():
        raise ValueError("Changed training inputs")
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("all", "base", "full"), default="all")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    train(args.output, args.stage, args.checkpoint)
