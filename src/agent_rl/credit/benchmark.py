"""Lock resource transitions and paired credit before opening five new NOAA AIS days."""
import argparse
import csv
import json
from pathlib import Path

from ..concurrent.env import BUCKETS, queues
from ..concurrent.benchmark import COLUMNS, SEEDS, TASKS, TAPES
from . import baseline, data, metrics, queue, train, world

ROOT = data.DATA.parent
DRAWS = 10000
HISTORICAL = ("risk_sl", "residual", "task_cvar", "deadline", "one_stage")
PRIMARY = ("deadline", "one_stage", "no_resource", "local_credit", "myopic")


def protocol(folder):
    base = Path(__file__).resolve().parents[1]
    prev = baseline.previous
    sources = prev.protocol(prev.ROOT)["sources"]
    for path in sorted((base / "credit").glob("*.py")):
        sources[path.relative_to(base).as_posix()] = data.digest(path)
    return dict(dev_sha256=data.digest(folder / "cases/dev.json"), sources=sources,
                previous_lock=data.digest(prev.ROOT / "lock.json"),
                train=list(train.TRAIN), horizon=queue.HORIZON, sample=train.SAMPLE,
                validation=list(train.VALID), validation_tapes=list(train.VALID_TAPES),
                thresholds=list(train.THRESHOLDS), ridge=world.RIDGE,
                dates=list(data.DAYS), tasks=list(TASKS), seeds=list(SEEDS), tapes=list(TAPES),
                policies=list(metrics.POLICIES), primary=list(PRIMARY), draws=DRAWS,
                limits={k: list(v) for k, v in train.LIMITS.items()},
                protection="FNR and CVaR90 <= deadline on matched runs",
                cluster="geographic zone within date",
                stable="All primary contrasts on each limited day and task need lower 95% bounds "
                       ">0 for both FNR and FPR gains, >=0 for loss, delay and query gains, "
                       "and 15/15 joint wins with all five conditions satisfied",
                open="All strategies share one supervised path")


def _fit(previous=None, *, smoke=False):
    if previous is None:
        previous = dict(baseline.restore(smoke=smoke))
    sample = train.cohorts(smoke)
    models = {}
    for task in TASKS:
        for seed in SEEDS[:1] if smoke else SEEDS:
            ref = previous[task, seed]
            policies, stamp = train.fit(sample, task, seed, ref, smoke=smoke)
            models[task, seed] = ref, policies, stamp
            print("Trained", task, seed, [(m.threshold, stamp["profiles"][p]["interventions"])
                                          for p, m in policies.items()], flush=True)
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
        yield from baseline.play(groups, task, tape, profile, name, ref)
        return
    m = policies[profile]
    decide = m.credit.policy(name, m.threshold)
    for group in groups:
        yield from queue.replay(group, task, tape, profile, m.act, decide)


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
    # Probe the learned effects only after the policy trajectories are closed.
    # All model variants see the same paired grant and denial states.
    for day, groups in panels.items():
        for task in TASKS:
            for seed in seeds:
                _, policies, _ = models[task, seed]
                for profile, m in policies.items():
                    for tape in tapes:
                        probes = list(queue.trials(groups, task, tape, profile, m.act,
                                                   8000 + tape + seed, .15 if day != "smoke" else 1.))
                        if not probes:
                            probes = list(queue.trials(groups, task, tape, profile, m.act,
                                                       8000 + tape + seed, 1.))
                        yield dict(day=day, task=task, seed=seed, tape=tape, profile=profile,
                                   **world.diagnostics(m.credit, probes))
        print(f"Diagnosed {day}", flush=True)


def run(output, *, folder=ROOT, smoke=False, trained=None):
    if output.exists():
        raise FileExistsError(output)
    if smoke:
        models = _fit(smoke=True)
        seeds, tapes, draws = SEEDS[:1], TAPES[:1], 100
        panels = {"smoke": queues(train.former.load(train.VALID[-1])[240:480])}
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
    with (output / "effects.csv").open("x", encoding="utf-8", newline="") as f:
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
