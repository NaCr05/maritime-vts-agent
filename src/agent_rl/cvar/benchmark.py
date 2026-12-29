"""Freeze before opening five new UTC dates. Replay each strategy on a common roster."""
import argparse
import csv
import json
from pathlib import Path

from ..concurrent.env import BUCKETS, queues
from ..world import benchmark as prior
from ..world import data as archive
from ..world.sim import replay
from . import control, data, metrics, objective, returns

ROOT = data.DATA.parent
SEEDS, TASKS, TAPES = prior.SEEDS, prior.TASKS, prior.TAPES
TRAIN_WORLD = archive.TRAIN_WORLD
PRIMARY = ("residual", "world_crl", "myopic", "load_only")
DRAWS = 10000


def protocol(folder):
    base = Path(__file__).resolve().parents[1]
    sources = prior.protocol(prior.ROOT)["sources"]
    for path in sorted((base / "cvar").glob("*.py")):
        sources[path.relative_to(base).as_posix()] = data.digest(path)
    return dict(dev_sha256=data.digest(folder / "cases/dev.json"), sources=sources,
                previous_lock=data.digest(prior.ROOT / "lock.json"),
                dates=list(data.DAYS), tasks=list(TASKS), seeds=list(SEEDS), tapes=list(TAPES),
                policies=list(metrics.POLICIES), draws=DRAWS, cluster="geographic zone within date",
                world_day=TRAIN_WORLD, calibration=list(control.CALIBRATION),
                calibration_tapes=list(control.CAL_TAPES), rounds=control.STEPS,
                primary=list(PRIMARY), caps={k: list(v) for k, v in control.LIMITS.items()},
                protection="FNR and worst-decile mean vessel loss <= paired residual",
                stable="All primary contrasts on all limited dates and tasks require positive "
                       "lower 95% bounds on loss, FNR and delay gains, and 15/15 joint wins "
                       "with all five constraints met in each run",
                open="All policies must reproduce the supervised action path")


def _models(previous=None, *, smoke=False):
    seeds = SEEDS[:1] if smoke else SEEDS
    if previous is None:
        previous = prior._fit(prior.ROOT, seeds, smoke=smoke)
    if not smoke:
        lock = json.loads((prior.ROOT / "lock.json").read_text(encoding="utf-8"))
        if prior._stamps(previous) != lock.pop("fits") or prior.protocol(prior.ROOT) != lock:
            raise ValueError("Frozen world baseline changed")
    train = prior.old.develop(prior.old.ROOT)[0]
    training = archive.load(TRAIN_WORLD)
    validation = [archive.load(d) for d in control.CALIBRATION]
    if smoke:
        train, training = train[:160], training[:120]
        validation = [rows[:150] for rows in validation]
    models = {}
    for task in TASKS:
        for seed in seeds:
            ref = previous[task, seed]
            policies, stamp = control.fit(train, training, validation, ref[0], task, seed,
                                          steps=2 if smoke else control.STEPS)
            models[task, seed] = ref, policies, stamp
            status = stamp["fits"]["task_cvar"]
            print(f"Trained {task} seed {seed} selected {status['selected']} "
                  f"fallback {status['fallback']}", flush=True)
    return models


def _stamps(models):
    return [models[t, s][2] for t in TASKS for s in SEEDS]


def freeze(path, *, folder=ROOT, previous=None, retain=False):
    if path.exists():
        raise FileExistsError(path)
    spec = protocol(folder)
    models = _models(previous)
    save_lock(path, folder, spec, models)
    if retain:
        return models


def save_lock(path, folder, spec, models):
    dev = json.loads((folder / "cases/dev.json").read_text(encoding="utf-8"))
    if dev["verified_previous"] != data.archived() or spec["dates"] != sorted(data.DAYS):
        raise ValueError("Historical archive mismatch")
    if spec != protocol(folder):
        raise ValueError("Protocol changed during training")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as f:
        # One line per fit keeps large calibration tables easy to diff.
        print(json.dumps(spec, indent=2).rstrip()[:-1].rstrip() + ',\n  "fits": [', file=f)
        rows = [json.dumps(s, allow_nan=False, separators=(",", ":")) for s in _stamps(models)]
        print(",\n".join("    " + row for row in rows), file=f)
        print("  ]\n}", file=f)


def verify(folder, trained):
    lock = json.loads((folder / "lock.json").read_text(encoding="utf-8"))
    fits = lock.pop("fits")
    dev = json.loads((folder / "cases/dev.json").read_text(encoding="utf-8"))
    if lock != protocol(folder) or dev["verified_previous"] != data.archived():
        raise ValueError("Changed inputs or protocol")
    models = _models() if trained is None else trained
    if _stamps(models) != fits:
        raise ValueError("Policy fingerprint mismatch")
    blind = json.loads((folder / "cases/blind.json").read_text(encoding="utf-8"))
    if blind["dev_sha256"] != lock["dev_sha256"]:
        raise ValueError("Changed exclusions")
    return models


def _play(groups, task, tape, profile, policy, model):
    (old, pair, _), policies, _ = model
    if profile == "open" or policy in ("risk_sl", "priority_sl", "residual", "world_crl"):
        rule = "risk_sl" if profile == "open" else policy
        yield from prior._rollout(groups, task, tape, profile, rule, old, pair, None)
        return
    chosen = policies[profile, policy]
    if chosen is None:
        yield from prior._rollout(groups, task, tape, profile, "residual", old, pair, None)
        return
    future = None if policy == "myopic" else chosen.plans[profile]
    for group in groups:
        yield from replay(group, task, tape, profile, chosen.act, future)


def _rows(panels, models, seeds, tapes, writer):
    for day, groups in panels.items():
        for task in TASKS:
            for profile in BUCKETS:
                for seed in seeds:
                    model = models[task, seed]
                    for tape in tapes:
                        # Shared guard has exactly one policy. Reuse its deterministic
                        # path, without sharing any limited-budget rollout.
                        guard = None
                        if profile == "open":
                            guard = list(_play(groups, task, tape, profile, "risk_sl", model))
                        for policy in metrics.POLICIES:
                            prefix = (day, task, profile, policy, seed, tape)
                            batch = guard if guard is not None else _play(
                                groups, task, tape, profile, policy, model)
                            for row in batch:
                                writer.writerow((*prefix, row["zone"], row["vessel"], row["arrival"],
                                                 int(row["target"]), int(row["alert"]), row["tick"],
                                                 row["queries"], row["failures"], row["loss"],
                                                 row["peak"], row["denied"], row["first_query"], row["path"]))
                                yield dict(row, day=day, task=task, profile=profile, policy=policy,
                                           seed=seed, tape=tape)
                print(f"Scored {day} {task} {profile}", flush=True)


def _diagnose(panels, models, seeds, tapes):
    for day, groups in panels.items():
        records = [r for group in groups for r in group]
        for task in TASKS:
            for seed in seeds:
                _, policies, stamp = models[task, seed]
                fit = stamp["fits"][metrics.FOCAL]
                for tape in tapes:
                    traces = list(returns.tapes(records, task, seed, fault_tape=tape))
                    for profile in control.PROFILES:
                        policy = policies[profile, metrics.FOCAL]
                        index = fit["selected"][profile]
                        p = objective.Prices(**fit["rounds"][index]["prices"])
                        stats = returns.diagnostic(traces if policy else [], policy.raw if policy else None,
                                                   policy.correction if policy else {}, task, p)
                        yield dict(day=day, task=task, seed=seed, tape=tape, profile=profile,
                                   fallback=int(policy is None), **stats)


def run(output, *, folder=ROOT, smoke=False, trained=None):
    if output.exists():
        raise FileExistsError(output)
    if smoke:
        models = _models(smoke=True)
        seeds, tapes, draws = SEEDS[:1], TAPES[:1], 100
        panels = {"smoke": queues(archive.load(archive.VALID)[150:240])}
    else:
        models = verify(folder, trained)
        seeds, tapes, draws = SEEDS, TAPES, DRAWS
        panels = {day: queues(data.load(day, folder / "cases")) for day in data.DAYS}
    output.mkdir(parents=True, exist_ok=False)
    with (output / "paths.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(prior.old.COLUMNS)
        metrics.report(_rows(panels, models, seeds, tapes, writer), output, draws=draws)
    # This separate diagnostic may use both future branches only after scoring.
    scores = list(_diagnose(panels, models, seeds, tapes))
    with (output / "returns.csv").open("x", encoding="utf-8", newline="") as f:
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
            parser.error("Smoke runs do not produce a lock")
        freeze(args.freeze, folder=args.folder)
    else:
        run(args.output, folder=args.folder, smoke=args.smoke)
