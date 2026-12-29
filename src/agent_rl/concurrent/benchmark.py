"""Freeze January policies, then audit later UTC panels without refitting on them."""
import argparse
import csv
import json
from pathlib import Path

from ..stream.env import TASKS
from ..stream.policy import SEEDS
from . import data
from .env import BUCKETS, POLICIES, queues, replay
from .metrics import report
from .policy import fit

ROOT = data.DATA.parent
TAPES = (29, 53, 83)
DRAWS = 10000
COLUMNS = ("day", "task", "profile", "policy", "seed", "tape", "zone", "vessel",
           "arrival", "target", "alert", "tick", "queries", "failures", "loss",
           "peak", "denied", "first_query", "path")


def protocol(folder):
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / "concurrent").glob("*.py"))
    files += [root / "stream" / n for n in ("env.py", "risk.py", "policy.py", "data.py", "prepare.py")]
    files += [root / "hierarchical/prepare.py"]
    return dict(dev_sha256=data.digest(folder / "cases/dev.json"),
                sources={f.relative_to(root).as_posix(): data.digest(f) for f in files},
                dates=list(data.DAYS), tasks=list(TASKS), seeds=list(SEEDS), tapes=list(TAPES),
                policies=list(POLICIES), buckets={k: list(b) if b else None for k, b in BUCKETS.items()},
                draws=DRAWS, cluster="geographic zone within UTC day",
                primary="tight and medium vs risk_sl, priority_sl and local for each date and task",
                stable="Every primary loss contrast needs a positive lower 95% bound and 15/15 wins",
                simple="Uncapped residual must exactly reproduce risk_sl action paths",
                expansion="Compare residual vs veto, which may only query on a supervised request")


def develop(folder):
    train = [ship for day in data.TRAIN for ship in data.load(day, folder / "cases")]
    valid = data.load(data.VALID, folder / "cases")
    if len({r.case_id for r in train + valid}) != len(train) + len(valid):
        raise ValueError("Repeated development ID")
    return train, valid


def train_all(train, valid, seeds):
    for task in TASKS:
        for seed in seeds:
            model = fit(train, valid, task, seed)
            print(f"Trained {task} seed {seed}", flush=True)
            yield (task, seed), model


def freeze(path, *, folder=ROOT, retain=False):
    if path.exists():
        raise FileExistsError(path)
    lock = protocol(folder)
    cache, stamps = {}, []
    for key, model in train_all(*develop(folder), SEEDS):
        stamps.append(model[2])
        if retain:
            cache[key] = model
    if protocol(folder) != lock:
        raise ValueError("Source or data changed during training")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as f:
        print(json.dumps(dict(**lock, fits=stamps), indent=2), file=f)
    return cache


def _models(folder, trained):
    lock = json.loads((folder / "lock.json").read_text(encoding="utf-8"))
    stamps = lock.pop("fits")
    if lock != protocol(folder):
        raise ValueError("Changed development data, code or protocol")
    train, valid = develop(folder)
    models = trained if trained is not None else dict(train_all(train, valid, SEEDS))
    if [models[t, s][2] for t in TASKS for s in SEEDS] != stamps:
        raise ValueError("Changed policy signatures")
    audit = json.loads((folder / "cases/blind.json").read_text(encoding="utf-8"))
    if audit["dev_sha256"] != lock["dev_sha256"]:
        raise ValueError("Different exclusion set")
    return models


def _rows(panels, models, seeds, tapes, writer):
    for day, groups in panels.items():
        for task in TASKS:
            for profile in BUCKETS:
                for seed in seeds:
                    worker, plans, _ = models[task, seed]
                    for tape in tapes:
                        for policy in POLICIES:
                            prefix = (day, task, profile, policy, seed, tape)
                            for queue in groups:
                                for row in replay(queue, task, tape, profile, policy,
                                                  worker, plans.get(profile)):
                                    writer.writerow((*prefix, row["zone"], row["vessel"], row["arrival"],
                                                     int(row["target"]), int(row["alert"]), row["tick"],
                                                     row["queries"], row["failures"], row["loss"],
                                                     row["peak"], row["denied"], row["first_query"], row["path"]))
                                    row.update(day=day, task=task, profile=profile, policy=policy,
                                               seed=seed, tape=tape)
                                    yield row
                print(f"Scored {day} {task} {profile}", flush=True)


def run(output, *, folder=ROOT, smoke=False, trained=None):
    if output.exists():
        raise FileExistsError(output)
    if smoke:
        # Standalone engineering exercise, never used for the reported scores.
        train, valid = develop(folder)
        seeds, tapes, draws = SEEDS[:1], TAPES[:1], 100
        models = dict(train_all(train[:160], valid[:150], seeds))
        panels = {"january": queues(valid[150:210])}
    else:
        seeds, tapes, draws = SEEDS, TAPES, DRAWS
        models = _models(folder, trained)
        panels = {day: queues(data.load(day, folder / "cases")) for day in data.DAYS}
    output.mkdir(parents=True, exist_ok=False)
    with (output / "paths.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        report(_rows(panels, models, seeds, tapes, writer), output, draws=draws)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", type=Path)
    mode.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--folder", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.freeze:
        if args.smoke:
            parser.error("Smoke runs do not produce a freeze")
        freeze(args.freeze, folder=args.folder)
    else:
        run(args.output, folder=args.folder, smoke=args.smoke)
