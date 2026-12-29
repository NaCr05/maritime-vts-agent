"""Fit exchange policies on eight development days before opening twelve blind days."""
import argparse
import csv
import json
from pathlib import Path

from ..concurrent.env import BUCKETS, queues
from ..concurrent.benchmark import COLUMNS, SEEDS, TASKS, TAPES
from ..credit.queue import HORIZON
from ..credit.world import RIDGE
from ..world.limits import LIMITS
from . import auction, baseline, data, metrics, train

ROOT = data.DATA.parent
DRAWS = 10000
HISTORICAL = metrics.POLICIES[:4]
PRIMARY = ("joint", "fixed_order", "linear", "myopic", "imitation")


def protocol(folder):
    base = Path(__file__).resolve().parents[1]
    prev = baseline.previous
    sources = prev.protocol(prev.ROOT)["sources"]
    for path in sorted((base / "exchange").glob("*.py")):
        sources[path.relative_to(base).as_posix()] = data.digest(path)
    return dict(dev_sha256=data.digest(folder / "cases/dev.json"), sources=sources,
                previous_lock=data.digest(prev.ROOT / "lock.json"),
                train=list(data.TRAIN), horizon=HORIZON, width=auction.WIDTH, history=auction.STEPS,
                validation=list(data.VALID), validation_tapes=list(train.VALID_TAPES),
                thresholds=list(train.THRESHOLDS), probabilities=list(train.PROBABILITIES),
                epochs=train.EPOCHS, hidden=train.HIDDEN, ridge=RIDGE,
                bootstrap_seed=metrics.BOOTSTRAP_SEED,
                dates=list(data.DAYS), tasks=list(TASKS), seeds=list(SEEDS), tapes=list(TAPES),
                policies=list(metrics.POLICIES), primary=list(PRIMARY), draws=DRAWS,
                limits={k: list(v) for k, v in LIMITS.items()},
                protection="FNR and CVaR90 <= joint on matched runs",
                cluster="geographic zone within date",
                stable="All primary contrasts on each limited day and task need lower 95% bounds "
                       ">0 for both FNR and FPR gains, >=0 for loss, delay and query gains, "
                       "and 15/15 joint wins with all five conditions satisfied",
                open="All strategies share one supervised path")


def _fit(previous=None, *, folder=ROOT, smoke=False):
    if previous is None:
        previous = baseline.restore(smoke=smoke)
    sample = train.cohorts(folder, smoke)
    models = {}
    for task in TASKS:
        for seed in SEEDS[:1] if smoke else SEEDS:
            ref = previous[task, seed]
            policies, stamp = train.fit(sample, task, seed, ref, smoke=smoke)
            models[task, seed] = ref, policies, stamp
    return models


def _stamps(models):
    return [models[t, s][2] for t in TASKS for s in SEEDS]


def freeze(path, *, folder=ROOT, previous=None, retain=False):
    if path.exists():
        raise FileExistsError(path)
    spec = protocol(folder)
    models = _fit(previous, folder=folder)
    save_lock(path, folder, spec, models)
    if retain:
        return models


def save_lock(path, folder, spec, models):
    dev = json.loads((folder / "cases/dev.json").read_text(encoding="utf-8"))
    if dev["verified_previous"] != data.archived() or spec != protocol(folder):
        raise ValueError("Development data or code changed")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as f:
        print(json.dumps(dict(**spec, fits=_stamps(models)), indent=2, allow_nan=False), file=f)


def verify(folder, trained):
    spec = json.loads((folder / "lock.json").read_text(encoding="utf-8"))
    stamps = spec.pop("fits")
    dev = json.loads((folder / "cases/dev.json").read_text(encoding="utf-8"))
    if spec != protocol(folder) or dev["verified_previous"] != data.archived():
        raise ValueError("Changed inputs or protocol")
    for day in data.DEV:
        data.load(day, folder / "cases")
    models = _fit(folder=folder) if trained is None else trained
    if _stamps(models) != stamps:
        raise ValueError("Policy signature mismatch")
    audit = json.loads((folder / "cases/blind.json").read_text(encoding="utf-8"))
    if (audit["dev_sha256"] != spec["dev_sha256"]
            or audit["lock_sha256"] != data.digest(folder / "lock.json")):
        raise ValueError("Changed exclusions or freeze")
    return models


def play(groups, task, tape, profile, name, model, counts):
    ref, policies, _ = model
    if name in HISTORICAL or profile == "open":
        yield from baseline.previous.play(groups, task, tape, profile, name, ref)
        return
    m = policies[profile]
    yield from auction.replay(groups, task, tape, profile, m.act, m.policy(name), counts)


def _rows(panels, models, seeds, tapes, writer, actions):
    for day, groups in panels.items():
        for task in TASKS:
            for profile in BUCKETS:
                for seed in seeds:
                    model = models[task, seed]
                    for tape in tapes:
                        guard = None
                        if profile == "open":
                            guard = list(play(groups, task, tape, profile, "risk_sl", model, None))
                        for name in metrics.POLICIES:
                            prefix = (day, task, profile, name, seed, tape)
                            counts = auction.Counts()
                            batch = guard if guard is not None else play(
                                groups, task, tape, profile, name, model, counts)
                            for row in batch:
                                writer.writerow((*prefix, row["zone"], row["vessel"], row["arrival"],
                                                 int(row["target"]), int(row["alert"]), row["tick"],
                                                 row["queries"], row["failures"], row["loss"],
                                                 row["peak"], row["denied"], row["first_query"], row["path"]))
                                yield dict(row, day=day, task=task, profile=profile, policy=name,
                                           seed=seed, tape=tape)
                            if profile != "open" and name in train.MODES:
                                actions.writerow(dict(day=day, task=task, profile=profile, seed=seed,
                                                      tape=tape, policy=name, **vars(counts)))
                print(f"Scored {day} {task} {profile}", flush=True)


def _diagnostics(panels, models, seeds, tapes):
    for day, groups in panels.items():
        for task in TASKS:
            for i, seed in enumerate(seeds):
                tape = tapes[i % len(tapes)]
                for profile, m in models[task, seed][1].items():
                    samples = list(auction.collect(groups, task, tape, profile, m.act, 9700 + seed))
                    for scores in train.diagnostics(samples, m.models):
                        yield dict(day=day, task=task, profile=profile, seed=seed, tape=tape, **scores)
        print(f"Diagnosed {day}", flush=True)


def run(output, *, folder=ROOT, smoke=False, trained=None):
    if output.exists():
        raise FileExistsError(output)
    if smoke:
        models = _fit(folder=folder, smoke=True)
        seeds, tapes, draws = SEEDS[:1], TAPES[:1], 100
        panels = {"smoke": queues(data.load(data.VALID[-1], folder / "cases")[:300])}
    else:
        models = verify(folder, trained)
        seeds, tapes, draws = SEEDS, TAPES, DRAWS
        panels = {day: queues(data.load(day, folder / "cases")) for day in data.DAYS}
    output.mkdir(parents=True, exist_ok=False)
    with ((output / "paths.csv").open("x", encoding="utf-8", newline="") as f,
          (output / "actions.csv").open("x", encoding="utf-8", newline="") as g):
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        fields = ("day", "task", "profile", "seed", "tape", "policy", *vars(auction.Counts()))
        actions = csv.DictWriter(g, fieldnames=fields, lineterminator="\n")
        actions.writeheader()
        metrics.report(_rows(panels, models, seeds, tapes, writer, actions), output, draws=draws)
    # Keep counterfactual prediction probes separate from live decisions.
    scores = list(_diagnostics(panels, models, seeds, tapes))
    with (output / "forecasts.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=scores[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(scores)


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
            parser.error("Smoke runs cannot produce a freeze")
        freeze(args.freeze, folder=args.folder)
    else:
        run(args.output, folder=args.folder, smoke=args.smoke)
