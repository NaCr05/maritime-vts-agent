"""Freeze the world model and dual selection before scoring new UTC panels."""
import argparse
import csv
import json
from pathlib import Path

from ..concurrent import benchmark as old
from ..concurrent.env import BUCKETS, queues
from ..stream.env import TASKS
from ..stream.policy import SEEDS
from . import control, data, metrics, sim
from .limits import LIMITS

ROOT = data.DATA.parent
TAPES = old.TAPES
CONTROLS = ("risk_sl", "priority_sl", "risk_voi", "residual")
POLICIES = (*CONTROLS, "world", "exogenous", "myopic", "world_crl")


def protocol(folder):
    base = Path(__file__).resolve().parents[1]
    prior = old.protocol(old.ROOT)
    sources = dict(prior["sources"])
    for path in sorted((base / "world").glob("*.py")):
        sources[path.relative_to(base).as_posix()] = data.digest(path)
    return dict(dev_sha256=data.digest(folder / "cases/dev.json"),
                previous_lock=data.digest(old.ROOT / "lock.json"), sources=sources,
                dates=list(data.DAYS), tasks=list(TASKS), seeds=list(SEEDS), tapes=list(TAPES),
                policies=list(POLICIES), buckets=prior["buckets"], draws=old.DRAWS,
                cluster=prior["cluster"], limits={k: list(v) for k, v in LIMITS.items()},
                development=list(data.DEV), validation_tapes=list(control.VALID_TAPES),
                primary="Each tight and medium date/task vs residual, myopic and exogenous",
                stable="Both loss and FNR lower 95% bounds positive and 15/15 joint wins "
                       "in every primary contrast. Each win requires all three caps.",
                simple="On open, all four new policies must exactly reproduce risk_sl paths",
                diagnostic="Compare next-load forecasts at funded bid opportunities on world_crl paths")


def _fit(folder, seeds, *, previous=None, smoke=False):
    train, valid = old.develop(old.ROOT)
    training, calibration = [data.load(day, folder / "cases") for day in data.DEV]
    if smoke:
        train, valid = train[:160], valid[:150]
        training, calibration = training[:120], calibration[:150]
    if previous is None:
        previous = dict(old.train_all(train, valid, seeds))
    if not smoke:
        lock = json.loads((old.ROOT / "lock.json").read_text(encoding="utf-8"))
        if lock.pop("fits") != [previous[t, s][2] for t in TASKS for s in SEEDS] or (
                lock != old.protocol(old.ROOT)):
            raise ValueError("Previous baseline or protocol mismatch")
    models = {}
    for task in TASKS:
        for seed in seeds:
            ref = previous[task, seed]
            pair, stamps = control.fit(train, training, calibration, ref[0], task, seed,
                                       rounds=2 if smoke else control.ROUNDS)
            models[task, seed] = ref, pair, stamps
            print(f"Calibrated {task} seed {seed}", flush=True)
    return models


def _stamps(models):
    return [stamp for task in TASKS for seed in SEEDS for stamp in models[task, seed][2]]


def freeze(path, *, folder=ROOT, previous=None, retain=False):
    if path.exists():
        raise FileExistsError(path)
    spec = protocol(folder)
    models = _fit(folder, SEEDS, previous=previous)
    if protocol(folder) != spec:
        raise ValueError("Source or protocol changed during training")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as f:
        print(json.dumps(dict(**spec, fits=_stamps(models)), indent=2, allow_nan=False), file=f)
    if retain:
        return models


def _models(folder, trained):
    lock = json.loads((folder / "lock.json").read_text(encoding="utf-8"))
    expected = lock.pop("fits")
    if lock != protocol(folder):
        raise ValueError("Changed protocol or development data")
    for day in data.DEV:
        data.load(day, folder / "cases")
    models = _fit(folder, SEEDS) if trained is None else trained
    if _stamps(models) != expected:
        raise ValueError("Changed policy signatures")
    audit = json.loads((folder / "cases/blind.json").read_text(encoding="utf-8"))
    if audit["dev_sha256"] != lock["dev_sha256"]:
        raise ValueError("Development exclusions changed")
    return models


def _rollout(groups, task, tape, profile, policy, ref, pair, probe):
    worker, plans, _ = ref
    if policy in CONTROLS or profile == "open":
        rule = policy if policy in CONTROLS else "risk_sl"
        for group in groups:
            yield from old.replay(group, task, tape, profile, rule, worker, plans.get(profile))
        return
    base, winner = pair[profile]
    chosen = base if policy == "world" else winner
    future = {"world": base.conditioned, "world_crl": winner.conditioned,
              "exogenous": winner.exogenous, "myopic": None}[policy]
    for group in groups:
        yield from sim.replay(group, task, tape, profile, chosen.act, future, forecast=probe)


def _rows(panels, models, seeds, tapes, writer, forecasts):
    for day, groups in panels.items():
        for task in TASKS:
            for profile in BUCKETS:
                for seed in seeds:
                    ref, pair, _ = models[task, seed]
                    for tape in tapes:
                        for policy in POLICIES:
                            probe = (sim.Forecast(pair[profile][1].model)
                                     if profile != "open" and policy == metrics.FOCAL else None)
                            prefix = dict(day=day, task=task, profile=profile, policy=policy,
                                          seed=seed, tape=tape)
                            for row in _rollout(groups, task, tape, profile, policy, ref, pair, probe):
                                writer.writerow((*prefix.values(), row["zone"], row["vessel"], row["arrival"],
                                                 int(row["target"]), int(row["alert"]), row["tick"],
                                                 row["queries"], row["failures"], row["loss"],
                                                 row["peak"], row["denied"], row["first_query"], row["path"]))
                                row.update(prefix)
                                yield row
                            if probe is not None:
                                forecasts.append(dict(**prefix, **probe.report()))
                print(f"Scored {day} {task} {profile}", flush=True)


def run(output, *, folder=ROOT, smoke=False, trained=None):
    if output.exists():
        raise FileExistsError(output)
    if smoke:
        seeds, tapes, draws = SEEDS[:1], TAPES[:1], 100
        models = _fit(folder, seeds, smoke=True)
        panels = {"development": queues(data.load(data.VALID, folder / "cases")[150:210])}
    else:
        seeds, tapes, draws = SEEDS, TAPES, old.DRAWS
        models = _models(folder, trained)
        panels = {day: queues(data.load(day, folder / "cases")) for day in data.DAYS}
    output.mkdir(parents=True, exist_ok=False)
    forecasts = []
    with (output / "paths.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(old.COLUMNS)
        metrics.report(_rows(panels, models, seeds, tapes, writer, forecasts), output, draws=draws)
    with (output / "forecast.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=forecasts[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(forecasts)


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
