"""Freeze development choices, then evaluate all policies at identical service times."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import data, env, metrics, policy, prior, train

ROOT = data.DATA.parent
TASKS = ("slow", "sparse")
DRAWS = 10000


def write(path, obj):
    with path.open("x", encoding="utf-8", newline="") as f:
        print(json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False), file=f)


def protocol(folder):
    base = Path(__file__).resolve().parents[1]
    sources = sorted((base / "traffic").glob("*.py"))
    sources.extend(base / p for p in ("stream/env.py", "preference/ingest.py", "preference/metrics.py",
                                     "stream/prepare.py", "concurrent/data.py", "exchange/ingest.py"))
    return dict(sources={p.relative_to(base).as_posix(): data.digest(p) for p in sources},
                dev_sha256=data.digest(folder / "cases/dev.json"),
                train=list(data.TRAIN), validation=list(data.VALID), blind=list(data.DAYS),
                tasks=list(TASKS), profiles=env.PROFILES, seeds=list(train.SEEDS),
                tapes=list(train.TAPES), valid_tapes=list(train.VALID_TAPES),
                policies=list(train.POLICIES), focal="actor_critic", epochs=train.EPOCHS,
                draws=DRAWS, bootstrap_seed=metrics.BOOTSTRAP_SEED, cluster="paired UTC days",
                quota="floor(cumulative arrivals / profile period) at every UTC tick, failures count",
                main="Unseen FNR, FPR and delay strictly lower, fleet loss nonincreasing, equal spend. "
                     "Require pooled results, upper CI, every day and every seed-tape against soft. "
                     "Use myopic for the additional effect of future advantage terms.")


def panels(days, folder):
    return [prior.prepare(data.load(d, folder / "cases")) for d in days]


def _actor(entry):
    if train.select(entry["history"]) != entry["choice"]:
        raise ValueError("Changed validation choice")
    for item in entry["history"]:
        w = np.asarray(item["weights"])
        if w.shape != policy.SHAPE or not np.isfinite(w).all():
            raise ValueError("Invalid actor weights")
    return np.asarray(entry["history"][entry["choice"]]["weights"])


def _files():
    for task in TASKS:
        yield f"{task}.json"
        for profile in env.PROFILES:
            yield f"{task}-{profile}.json"
            for seed in train.SEEDS:
                yield f"{task}-{profile}-{seed}.json"


def freeze(folder=ROOT):
    lock = folder / "lock.json"
    if lock.exists():
        raise FileExistsError(lock)
    spec = protocol(folder)
    fit = folder / "weights"
    fit.mkdir()
    training = panels(data.TRAIN, folder)
    valid = panels(data.VALID, folder)
    for task in TASKS:
        table = prior.fit(training, task)
        write(fit / f"{task}.json", table.tolist())
        for p in env.PROFILES:
            soft = train.calibrate(valid, task, p, table)
            initial = _actor(soft)
            write(fit / f"{task}-{p}.json", soft)
            print("Calibrated", task, p, soft["choice"], flush=True)
            for seed in train.SEEDS:
                entries = {}
                for h, name in enumerate(train.POLICIES[2:]):
                    entry = train.learn(training, valid, task, p, seed, table, initial, horizon=h)
                    entries[name] = entry
                    print("Trained", task, p, seed, name, entry["choice"] + 1, flush=True)
                write(fit / f"{task}-{p}-{seed}.json", entries)
    if protocol(folder) != spec:
        raise ValueError("Protocol changed during training")
    write(lock, dict(spec, models={f: data.digest(fit / f) for f in _files()}))
    read_lock(folder)


def read_lock(folder=ROOT):
    spec = data._read(folder / "lock.json")
    files = spec.pop("models")
    if spec != protocol(folder) or set(files) != set(_files()):
        raise ValueError("Changed protocol")
    fit = folder / "weights"
    for name, sha in files.items():
        if data.digest(fit / name) != sha:
            raise ValueError("Changed model")
    tables, actors = {}, {}
    for task in TASKS:
        table = np.asarray(data._read(fit / f"{task}.json"))
        if table.shape != (prior.SIZE, 5) or not np.isfinite(table).all():
            raise ValueError("Corrupt prefix estimates")
        tables[task] = table
        for p in env.PROFILES:
            soft = data._read(fit / f"{task}-{p}.json")
            if len(soft["history"]) != len(train.OFFSETS) ** 2:
                raise ValueError("Incomplete validation grid")
            for seed in train.SEEDS:
                entries = data._read(fit / f"{task}-{p}-{seed}.json")
                if set(entries) != set(train.POLICIES[2:]):
                    raise ValueError("Missing horizon control")
                model = dict(greedy=policy.BASE, soft=_actor(soft))
                for name, entry in entries.items():
                    if len(entry["history"]) != train.EPOCHS or any(
                            len(item["critic"]) != 15 or item["updates"] != i * len(data.TRAIN) // 2
                            for i, item in enumerate(entry["history"], 1)):
                        raise ValueError("Missing joint updates")
                    model[name] = _actor(entry)
                actors[task, p, seed] = model
    return tables, actors


def evaluate(day, panel, tables, actors, seeds, tapes):
    for task, profile, tape in product(TASKS, env.PROFILES, tapes):
        # Reuse only identical deterministic policies. Keep paired records
        # for every training seed, never count them as additional dates.
        cache = {}
        for seed, name in product(seeds, train.POLICIES):
            w = actors[task, profile, seed][name]
            key = name == "greedy", w.tobytes()
            if key not in cache:
                cache[key] = env.rollout(panel, task, profile, [int(day.replace("-", "")), tape],
                                         tables[task], w, greedy=key[0])
            yield dict(task=task, profile=profile, day=day, seed=seed, tape=tape, policy=name,
                       **cache[key])


def run(output, folder=ROOT, *, smoke=False):
    tables, actors = read_lock(folder)
    days, seeds, tapes = data.DAYS, train.SEEDS, train.TAPES
    if smoke:
        days, seeds, tapes = data.VALID, seeds[:1], tapes[:1]
    output.mkdir(parents=True)
    rows = []
    for day in days:
        panel = panels([day], folder)[0]
        rows.extend(evaluate(day, panel, tables, actors, seeds, tapes))
        print("Replayed", day, len(panel.arrival), int(panel.scored.sum()), flush=True)
    report = metrics.summarize(rows, days, TASKS, env.PROFILES, seeds, tapes, train.POLICIES,
                               100 if smoke else DRAWS)
    for task, profile in product(TASKS, env.PROFILES):
        path = output / f"runs-{task}-{profile}.csv"
        with path.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(r for r in rows if (r["task"], r["profile"]) == (task, profile))
    write(output / "report.json", report)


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
            parser.error("Smoke evaluation must use frozen models")
        freeze(args.folder)
    else:
        run(args.output, args.folder, smoke=args.smoke)
