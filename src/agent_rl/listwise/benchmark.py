"""Freeze listwise and supervised rankers before admitting the six new AIS days."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path

from ..concurrent.benchmark import SEEDS, TAPES, TASKS
from ..exchange import baseline
from ..preference import benchmark as previous, desk, learning
from . import data, metrics, ranking, stopping, train

ROOT = data.DATA.parent
DRAWS = 10000


def protocol(folder):
    base = Path(__file__).resolve().parents[1]
    sources = previous.protocol(previous.ROOT)["sources"]
    for source in sorted((base / "listwise").glob("*.py")):
        sources[source.relative_to(base).as_posix()] = data.digest(source)
    return dict(sources=sources, dev_sha256=data.digest(folder / "cases/dev.json"),
                previous_lock=data.digest(previous.ROOT / "lock.json"),
                train=list(data.TRAIN), validation=list(data.VALID), days=list(data.DAYS),
                validation_tapes=list(train.VALID_TAPES), seeds=list(SEEDS), tapes=list(TAPES),
                tasks=list(TASKS), profiles={p: list(v) for p, v in desk.PROFILES.items()},
                policies=list(train.POLICIES), focal=train.POLICIES[-1],
                epochs=ranking.EPOCHS, width=ranking.WIDTH, temperature=ranking.TEMPERATURE,
                penalty=ranking.L2, rate=learning.RATE, offsets=list(train.OFFSETS),
                active_target=train.ACTIVE_TARGET, tolerance=train.TOLERANCE,
                stopping=dict(support=stopping.SUPPORT, price=stopping.TIME_PRICE,
                              cutoffs=list(stopping.CUTS), exploration=stopping.EXPLORATION_CUT),
                draws=DRAWS, bootstrap_seed=metrics.BOOTSTRAP_SEED, cluster="paired UTC days",
                stable="Each comparison requires strictly lower FNR, FPR and delay, loss no higher "
                       "at equal paid attempts, for pooled results, upper 95% bounds, every day "
                       "and each seed and tape combination across days")


def _panels(folder, smoke):
    training = [data.load(d, folder / "cases") for d in data.TRAIN]
    valid = [data.load(d, folder / "cases") for d in data.VALID]
    if smoke:
        return [training[0][:320]], [g[:min(180, len(g) // 2)] for g in valid]
    return training, valid


def _fit(folder, parent, *, learned=None, smoke=False):
    training, valid = _panels(folder, smoke)
    for task, seed in product(TASKS, SEEDS[:1] if smoke else SEEDS):
        weights, profiles = {}, {}
        for p in desk.PROFILES:
            base = parent[task, seed][1][p].act
            fitted = (train.learn(training, task, seed, p, base, smoke=smoke)
                      if learned is None else learned[task, seed, p])
            weights[p], profiles[p] = train.calibrate(valid, task, p, base, fitted)
            print("Calibrated", task, seed, p, weights[p]["cut"], weights[p]["offsets"], flush=True)
        yield dict(task=task, seed=seed, profiles=profiles), weights


def _write(path, obj):
    with path.open("x", encoding="utf-8", newline="") as f:
        print(json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")), file=f)


def _file(folder, task, seed):
    return folder / "weights" / f"{task}-{seed}.json"


def _check_dev(folder):
    dev = data._read(folder / "cases/dev.json")
    if (dev["verified_previous"] != data.archived() or dev["previous_ids"] != data.PREVIOUS_IDS
            or dev["reused"] != list(data.REUSED)):
        raise ValueError("Changed historical selection")
    for d in data.DEV:
        rows = data.load(d, folder / "cases")
        item = dev["panels"][d]
        if item["selected"] != len(rows) or (d in data.REUSED and
                item["csv_sha256"] != dev["verified_previous"][d]):
            raise ValueError("Development roster mismatch")
    return dev


def freeze(folder=ROOT, *, parent=None, learned=None):
    lock = folder / "lock.json"
    if lock.exists():
        raise FileExistsError(lock)
    spec = protocol(folder)
    _check_dev(folder)
    parent = baseline.restore() if parent is None else parent
    (folder / "weights").mkdir()
    fits = []
    for info, params in _fit(folder, parent, learned=learned):
        path = _file(folder, info["task"], info["seed"])
        _write(path, params)
        fits.append(dict(info, weights_sha256=data.digest(path)))
    if spec != protocol(folder):
        raise ValueError("Sources or calibration data changed")
    _write(lock, dict(spec, fits=fits))


def read_lock(folder=ROOT):
    lock = data._read(folder / "lock.json")
    fits = lock.pop("fits")
    if lock != protocol(folder) or [(f["task"], f["seed"]) for f in fits] != list(product(TASKS, SEEDS)):
        raise ValueError("Protocol or fitted policy grid changed")
    _check_dev(folder)
    weights = {}
    for f in fits:
        key = f["task"], f["seed"]
        path = _file(folder, *key)
        if data.digest(path) != f["weights_sha256"]:
            raise ValueError("Scheduler weights changed")
        payload = data._read(path)
        if set(payload) != set(desk.PROFILES):
            raise ValueError("Missing budget profile")
        for p, item in payload.items():
            info = f["profiles"][p]
            if item["cut"] != info["cut"] or item["offsets"] != info["offsets"]:
                raise ValueError("Unmatched calibration")
        weights[key] = payload
    return weights


def _batch(group, day, task, profile, seed, tape, base, rules):
    traces, totals = {}, []
    for name in train.POLICIES:
        policy, gate = rules[name]
        rows, ledger = stopping.replay(group, profile, task, tape, base, policy, gate)
        traces[name] = {r["vessel"]: (r["tick"], r["path"]) for r in rows}
        totals.append(dict(day=day, task=task, profile=profile, policy=name, seed=seed, tape=tape,
                           **previous.totals(rows), **ledger,
                           positive_ticks=sum(r["tick"] for r in rows if r["target"])))
    focal = traces[train.POLICIES[-1]]
    for row in totals:
        trace = traces[row["policy"]]
        row["changed"] = sum(trace[k] != x for k, x in focal.items())
        row["focal_earlier"] = sum(trace[k][0] > x[0] for k, x in focal.items())
        row["focal_later"] = sum(trace[k][0] < x[0] for k, x in focal.items())
    return totals


def run(output, *, folder=ROOT, parent=None, smoke=False):
    if output.exists():
        raise FileExistsError(output)
    if smoke:
        parent = baseline.restore(smoke=True) if parent is None else parent
        weights = {(m["task"], m["seed"]): w for m, w in _fit(folder, parent, smoke=True)}
        days, seeds, tapes = data.VALID, SEEDS[:1], TAPES[:1]
    else:
        weights = read_lock(folder)
        audit = data._read(folder / "cases/blind.json")
        if (audit["lock_sha256"] != data.digest(folder / "lock.json")
                or audit["dev_sha256"] != data.digest(folder / "cases/dev.json")):
            raise ValueError("Blind archive belongs to a different freeze")
        parent = baseline.restore() if parent is None else parent
        days, seeds, tapes = data.DAYS, SEEDS, TAPES
    policies = {}
    for (t, s), by_profile in weights.items():
        for p, payload in by_profile.items():
            worker = parent[t, s][1][p].act
            policies[t, s, p] = worker, train.restore(payload, worker)
    rows = []
    for day in days:
        group = data.load(day, folder / "cases")
        if smoke:
            start = min(180, len(group) // 2)
            group = group[start:start + 200]
        for t, p, s, f in product(TASKS, desk.PROFILES, seeds, tapes):
            rows.extend(_batch(group, day, t, p, s, f, *policies[t, s, p]))
        print("Closed", day, len(group), flush=True)
    report = metrics.summarize(rows, days, TASKS, desk.PROFILES, seeds, tapes,
                               train.POLICIES, 100 if smoke else DRAWS)
    output.mkdir(parents=True)
    for t, p in product(TASKS, desk.PROFILES):
        with (output / f"runs-{t}-{p}.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(r for r in rows if (r["task"], r["profile"]) == (t, p))
    _write(output / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--output", type=Path)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        if args.smoke:
            parser.error("No smoke freeze")
        freeze(args.folder)
    else:
        run(args.output, folder=args.folder, smoke=args.smoke)
