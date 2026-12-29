"""Lock deadline policies before opening five new NOAA AIS days."""
import argparse
import csv
import json
from pathlib import Path

from ..concurrent.env import BUCKETS, queues
from ..concurrent.benchmark import COLUMNS, SEEDS, TASKS, TAPES
from . import baseline, data, gain, metrics, sim, train

ROOT = data.DATA.parent
DRAWS = 10000
HISTORICAL = ("risk_sl", "residual", "world_crl", "task_cvar")
PRIMARY = ("task_cvar", "flat_time", "unmetered", "one_stage", "myopic")


def protocol(folder):
    base = Path(__file__).resolve().parents[1]
    sources = baseline.prev.protocol(baseline.prev.ROOT)["sources"]
    for path in sorted((base / "deadline").glob("*.py")):
        sources[path.relative_to(base).as_posix()] = data.digest(path)
    return dict(dev_sha256=data.digest(folder / "cases/dev.json"), sources=sources,
                previous_lock=data.digest(baseline.prev.ROOT / "lock.json"),
                train=list(train.TRAIN), calibration=train.CALIBRATE,
                validation=list(train.VALID), validation_tapes=list(train.TAPES),
                dates=list(data.DAYS), tasks=list(TASKS), seeds=list(SEEDS), tapes=list(TAPES),
                policies=list(metrics.POLICIES), primary=list(PRIMARY), draws=DRAWS,
                limits={k: list(v) for k, v in train.LIMITS.items()},
                protection="FNR <= task_cvar and CVaR90 <= residual on matched runs",
                cluster="geographic zone within date",
                stable="All primary contrasts on each limited day and task need lower 95% bounds "
                       ">=0 for loss and FNR gains, >0 for delay and query gains, "
                       "and 15/15 joint wins with all five conditions satisfied",
                open="All strategies share one supervised path")


def _fit(previous=None, *, smoke=False):
    if previous is None:
        previous = dict(baseline.all_models(smoke=smoke))
    records = baseline.clock.develop(baseline.clock.ROOT)[0]
    if smoke:
        records = records[:160]
    models = {}
    for task in TASKS:
        for seed in SEEDS[:1] if smoke else SEEDS:
            ref = previous[task, seed]
            policies, stamp = train.fit(records, task, seed, ref, smoke=smoke)
            models[task, seed] = ref, policies, stamp
            print(f"Trained {task} seed {seed} selected {stamp['selected']}", flush=True)
    return models


def _stamps(models):
    return [models[t, s][2] for t in TASKS for s in SEEDS]


def freeze(path, *, folder=ROOT, previous=None, retain=False):
    if path.exists():
        raise FileExistsError(path)
    spec = protocol(folder)
    models = _fit(previous)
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
    models = _fit() if trained is None else trained
    if _stamps(models) != stamps:
        raise ValueError("Policy signature mismatch")
    audit = json.loads((folder / "cases/blind.json").read_text(encoding="utf-8"))
    if audit["dev_sha256"] != spec["dev_sha256"]:
        raise ValueError("Changed exclusions")
    return models


def play(groups, task, tape, profile, name, model):
    ref, policies, _ = model
    if name in HISTORICAL or profile == "open":
        yield from baseline.run(groups, task, tape, profile, name, ref)
        return
    variant = name if name in ("one_stage", "flat_time") else metrics.FOCAL
    m = policies[profile, variant]
    future = None if name == "myopic" else m.future[profile]
    for group in groups:
        yield from sim.replay(group, task, tape, profile, m.act, future, metered=name != "unmetered")


def _rows(panels, models, seeds, tapes, writer):
    for day, groups in panels.items():
        for task in TASKS:
            for profile in BUCKETS:
                for seed in seeds:
                    model = models[task, seed]
                    for tape in tapes:
                        guard = None
                        if profile == "open":
                            guard = list(play(groups, task, tape, profile, "risk_sl", model))
                        for name in metrics.POLICIES:
                            prefix = (day, task, profile, name, seed, tape)
                            batch = guard if guard is not None else play(
                                groups, task, tape, profile, name, model)
                            for row in batch:
                                writer.writerow((*prefix, row["zone"], row["vessel"], row["arrival"],
                                                 int(row["target"]), int(row["alert"]), row["tick"],
                                                 row["queries"], row["failures"], row["loss"],
                                                 row["peak"], row["denied"], row["first_query"], row["path"]))
                                yield dict(row, day=day, task=task, profile=profile, policy=name,
                                           seed=seed, tape=tape)
                print(f"Scored {day} {task} {profile}", flush=True)


def _diagnostics(panels, models, seeds, tapes):
    for day, groups in panels.items():
        records = [r for group in groups for r in group]
        for task in TASKS:
            for seed in seeds:
                _, policies, stamp = models[task, seed]
                for tape in tapes:
                    traces = list(gain.traces(records, task, seed, fault_tape=tape))
                    results = {}
                    for profile in train.PROFILES:
                        m = policies[profile, metrics.FOCAL]
                        index = stamp["selected"][profile]
                        if index not in results:
                            probes = gain.pairs(traces, m.raw, task, m.prices, False)
                            results[index] = list(gain.diagnose(m.head, probes))
                        for score in results[index]:
                            yield dict(day=day, task=task, seed=seed, tape=tape,
                                       profile=profile, **score)
        print(f"Diagnosed {day}", flush=True)


def run(output, *, folder=ROOT, smoke=False, trained=None):
    if output.exists():
        raise FileExistsError(output)
    if smoke:
        models = _fit(smoke=True)
        seeds, tapes, draws = SEEDS[:1], TAPES[:1], 100
        panels = {"smoke": queues(train.history.load(train.CALIBRATE)[150:240])}
    else:
        models = verify(folder, trained)
        seeds, tapes, draws = SEEDS, TAPES, DRAWS
        panels = {day: queues(data.load(day, folder / "cases")) for day in data.DAYS}
    output.mkdir(parents=True, exist_ok=False)
    with (output / "paths.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        metrics.report(_rows(panels, models, seeds, tapes, writer), output, draws=draws)
    # No counterfactual probes on evaluation data before the trajectories are sealed.
    scores = list(_diagnostics(panels, models, seeds, tapes))
    with (output / "gain.csv").open("x", encoding="utf-8", newline="") as f:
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
