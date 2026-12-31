"""Fit causal forecasts, reply laws, ERM, Group DRO and calibration on historical panels."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from ..concurrent.data import digest
from ..exchange import gru
from ..nprank import rank
from ..recurrent import encoder
from ..traffic import prior
from ..traffic.benchmark import write
from ..world.data import _read
from . import data, flow, metrics as m, model, split

ROOT = data.DATA.parent


def stamp():
    base = Path(__file__).parent
    return {p: digest(base / p) for p in ("model.py", "split.py", "data.py", "flow.py", "fit.py")}


def generation():
    return dict(sources=stamp(), dev=digest(data.DATA / "dev.json"))


def train_shared(loader=data.load):
    x, y, a, b, traffic = [], [], [], [], []
    for date, mode in product(split.TRAIN, m.MODES):
        records = loader(date, mode)
        d = prior.prepare(records)
        traffic.append(d)
        x.append(encoder.ship_inputs(d))
        y.append(encoder.labels(records, d))
        windows, count = encoder.arrivals(d)
        a.append(windows[7:138])
        b.append(count[8:139, None])
    print("Training profiles", len(traffic), sum(map(len,x)), flush=True)
    ship, losses = encoder.fit_ship(np.concatenate(x), np.concatenate(y))
    fleet = gru.fit(np.concatenate(a), np.concatenate(b), encoder.SEED+1, epochs=20, hidden=8)
    shared = dict(ship={k: v.tolist() for k, v in ship.items()},
                  fleet={k: v.tolist() for k, v in fleet._p.items()}, losses=losses)
    tables = {t: prior.fit(traffic, t).tolist() for t in m.TASKS}
    laws = {t: model.observation_law(traffic, t).tolist() for t in m.TASKS}
    return dict(shared=shared, tables=tables, laws=laws)


def restore(spec):
    return (spec["shared"], {k: np.array(v) for k,v in spec["tables"].items()},
            {k: model.Filter(v) for k,v in spec["laws"].items()})


def panel(date, mode, shared):
    return encoder.encode(prior.prepare(data.load(date, mode)), shared)


def inputs(panels, dates, task, p, table, law, offset):
    samples = []
    for i, day in enumerate(dates):
        for mode in m.MODES:
            group = panels[day, mode]
            _, path = flow.rollout(group, task, p, [offset, i], table, law, flow.SUPERVISED)
            x = model.design(group, path)
            # Mode and date are training domains only, never a policy input.
            samples.append((x, group.day.labels[task], group.day.scored,
                            model.context(group.day, path.stop),
                            np.full(len(x), mode == "day"), np.full(len(x), i)))
    return tuple(np.concatenate(items) for items in zip(*samples, strict=True))


def scores(calibration, arm, spec):
    x, y, mask, _, standard, _ = calibration
    if arm == "legacy":
        x, y, mask = x[standard, :len(spec["weights"])], y[standard], mask[standard]
    return rank.predict(x, spec).round(8), y, mask


def calibrate(calibration, candidates):
    heads = {}
    for arm, spec in candidates.items():
        score, y, mask = scores(calibration, arm, spec)
        calibrator = rank.calibrate if arm == "legacy" else model.boundary
        heads[arm] = dict(model=spec, rule=calibrator(score, y, mask))
        if arm == "dro":
            heads["adaptive"] = model.adaptive(score, y, mask, calibration[3])
    return heads


def fit(training, calibration, seed):
    x, y, _, ctx, standard, index = training
    # Use the previous terminal ranking design on the staggered reference.
    # One group per traffic regime, date and immediate/continued decision.
    groups = index*4 + 2*standard + ctx%2
    estimators = dict(legacy=rank.fit(x[standard, :-12], y[standard], seed, rank.RANK_WEIGHT),
                      erm=model.fit(x, y, groups, False), dro=model.fit(x, y, groups, True))
    return calibrate(calibration, estimators)


def load(folder):
    shared_path = folder / "shared.json"
    file = _read(shared_path)
    version = generation()
    if version != file.pop("version"):
        raise ValueError("Changed feature pipeline")
    shared, tables, laws = restore(file)
    heads = {}
    for task,p in product(m.TASKS, m.PROFILES):
        spec = _read(folder / f"{task}-{p}.json")
        if (spec["task"], spec["profile"], spec["shared"]) != (task, p, digest(shared_path)):
            raise ValueError("Changed classifier dependencies")
        heads[task,p] = spec["heads"]
    return shared, tables, laws, heads


def train(folder, cache=None):
    version = generation()
    folder.mkdir(parents=True)
    path = folder / "shared.json"
    if cache is None:
        parameters = train_shared()
    else:
        cache = _read(cache)
        hashes = {f"{z}/{d}.csv": digest(data.DATA/z/f"{d}.csv")
                  for d,z in product(split.TRAIN, m.MODES)}
        if cache["inputs"] != hashes or cache["sources"] != stamp():
            raise ValueError("Precomputed training inputs changed")
        parameters = cache["parameters"]
    write(path, dict(version=version, **parameters))
    shared, tables, laws = restore(_read(path))
    panels = {(d,z): panel(d,z,shared) for d,z in product(split.TRAIN + split.CAL, m.MODES)}
    for i, (task,p) in enumerate(product(m.TASKS, m.PROFILES)):
        a = inputs(panels, split.TRAIN, task, p, tables[task], laws[task], 1023)
        b = inputs(panels, split.CAL, task, p, tables[task], laws[task], 1024)
        heads = fit(a, b, 2048+i)
        if version != generation():
            raise ValueError("Changed model during fitting")
        write(folder / f"{task}-{p}.json", dict(task=task, profile=p, heads=heads, shared=digest(path)))
        print("Fitted", task, p, len(a[0]), len(b[0]),
              [r["threshold"] for r in heads["adaptive"]], flush=True)
        del a, b
    load(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    train(args.weights, args.cache)
