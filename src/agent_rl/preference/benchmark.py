"""Lock full-day preference policies on May data before opening June panels."""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from ..concurrent.benchmark import SEEDS, TAPES, TASKS
from ..exchange import baseline
from . import data, desk, learning, metrics

ROOT = data.DATA.parent
DRAWS = 10000
VALID_TAPES = (18103, 18121)


def protocol(folder):
    base = Path(__file__).resolve().parents[1]
    prev = baseline.previous
    sources = prev.protocol(prev.ROOT)["sources"]
    extra = [base / "exchange" / f"{m}.py" for m in ("baseline", "ingest", "data", "source")]
    for path in extra + sorted((base / "preference").glob("*.py")):
        sources[path.relative_to(base).as_posix()] = data.digest(path)
    return dict(dev_sha256=data.digest(folder / "cases/dev.json"), sources=sources,
                previous_lock=data.digest(prev.ROOT / "lock.json"),
                train=list(data.TRAIN), validation=list(data.VALID), dates=list(data.DAYS),
                validation_tapes=list(VALID_TAPES), tasks=list(TASKS), seeds=list(SEEDS),
                tapes=list(TAPES), draws=DRAWS, bootstrap_seed=metrics.BOOTSTRAP_SEED,
                profiles={p: list(x) for p, x in desk.PROFILES.items()}, width=desk.WIDTH,
                policies=list(learning.POLICIES), primary="preference vs every comparator",
                horizon="UTC close, identical paid attempts per task, day, budget, seed and tape",
                sample=learning.RATE, ridge=learning.RIDGE,
                offsets={m: list(v) for m, v in learning.OFFSETS.items()},
                cluster="whole UTC day, all allocation decisions and paired runs together",
                stable="Both rates lower and delay and loss no higher at equal spend for pooled "
                       "estimates, upper 95% limits, every day and every seed/tape, per task/profile")


def totals(rows):
    return dict(n=len(rows), positive=sum(r["target"] for r in rows),
                miss=sum(r["target"] and not r["alert"] for r in rows),
                false_alarm=sum(not r["target"] and r["alert"] for r in rows),
                ticks=sum(r["tick"] for r in rows), queries=sum(r["queries"] for r in rows),
                failures=sum(r["failures"] for r in rows),
                loss=round(sum(r["loss"] for r in rows), 6))


def _train(training, task, seed, profile, worker):
    trials = [trial for i, group in enumerate(training) for trial in learning.collect(
        group, profile, task, 16100 + seed + i, worker, 17100 + seed + i)]
    models = learning.learn(trials)
    stamp = dict(states=len(trials), pairs=sum(len(t.x) * (len(t.x) - 1) // 2 for t in trials),
                 later_effect=sum(int(np.ptp(t.later) > 0) for t in trials),
                 hour_effect=sum(t.span >= 6 for t in trials),
                 max_minutes=10 * max(t.span for t in trials),
                 reversals=sum(int(not np.any((t.current == t.current.min()) & (v == v.min())))
                               for t in trials for v in [(t.current + t.later).round(7)]))
    return models, stamp


def _validate(valid, task, profile, worker, models, stamp):
    strategies, details = {}, {}
    for name, beta in models.items():
        scores = []
        for offset in learning.OFFSETS[name]:
            choose = learning.policy(beta, offset)
            rows = [r for group, tape in zip(valid, VALID_TAPES, strict=True)
                    for r in desk.replay(group, profile, task, tape, worker, choose)[0]]
            v = totals(rows)
            # Use only the disjoint validation panels to calibrate deferral.
            fnr = v["miss"] / max(1, v["positive"])
            fpr = v["false_alarm"] / max(1, v["n"] - v["positive"])
            scores.append(round((v["loss"] + .04 * v["ticks"]) / v["n"] + fnr + fpr, 8))
        best = min(range(len(scores)), key=lambda i: (scores[i], abs(learning.OFFSETS[name][i])))
        offset = learning.OFFSETS[name][best]
        digest = sha256(beta.astype("<f8").tobytes()).hexdigest()
        details[name] = dict(digest=digest, weights=beta.tolist(), offset=offset, validation=scores)
        strategies[name] = learning.policy(beta, offset)
    return strategies, dict(stamp, models=details)


def _fit(previous=None, *, folder=ROOT, smoke=False, learned=None):
    if previous is None:
        previous = baseline.restore(smoke=smoke)
    training = [data.load(day, folder / "cases") for day in data.TRAIN]
    valid = [data.load(day, folder / "cases") for day in data.VALID]
    if smoke:
        training = [training[0][:320]]
        valid = [g[:min(len(g) // 2, 180)] for g in valid]
    result = {}
    for task, seed in product(TASKS, SEEDS[:1] if smoke else SEEDS):
        ref = previous[task, seed]
        plan, profiles = {}, {}
        for profile in desk.PROFILES:
            worker = ref[1][profile].act
            fit = (_train(training, task, seed, profile, worker) if learned is None
                   else learned[task, seed, profile])
            strategies, profiles[profile] = _validate(valid, task, profile, worker, *fit)
            strategies["greedy"] = learning.greedy
            strategies["priority_sl"] = learning.priority(ref[0][0].clock[0])
            plan[profile] = worker, strategies
            print("Fitted", task, seed, profile, fit[1], flush=True)
        result[task, seed] = plan, dict(task=task, seed=seed, profiles=profiles)
    return result


def stamps(models):
    return [models[t, s][1] for t, s in product(TASKS, SEEDS)]


def save_lock(path, folder, spec, models):
    dev = data._read(folder / "cases/dev.json")
    if (spec != protocol(folder) or dev["verified_previous"] != data.archived()
            or dev["exclusion_sha256"] != data.EXCLUSION_SHA256):
        raise ValueError("Changed development data or sources")
    data._write(path, dict(spec, fits=stamps(models)))


def verify(folder, trained):
    lock = data._read(folder / "lock.json")
    frozen = lock.pop("fits")
    dev, blind = [data._read(folder / f"cases/{stage}.json") for stage in ("dev", "blind")]
    if (lock != protocol(folder) or dev["verified_previous"] != data.archived()
            or dev["exclusion_sha256"] != data.EXCLUSION_SHA256
            or blind["dev_sha256"] != lock["dev_sha256"]
            or blind["lock_sha256"] != data.digest(folder / "lock.json")):
        raise ValueError("Changed freeze, sources or exclusions")
    for day in data.DEV:
        data.load(day, folder / "cases")
    models = _fit(folder=folder) if trained is None else trained
    if stamps(models) != frozen:
        raise ValueError("Fitted policy mismatch")
    # Use the serialized policy for evaluation, even in a warm process.
    for fit in frozen:
        plan, _ = models[fit["task"], fit["seed"]]
        for profile, spec in fit["profiles"].items():
            for name in learning.MODES:
                params = spec["models"][name]
                beta = np.asarray(params["weights"], dtype="<f8")
                if (sha256(beta.tobytes()).hexdigest() != params["digest"]
                        or params["offset"] not in learning.OFFSETS[name]):
                    raise ValueError("Changed scheduler parameters")
                plan[profile][1][name] = learning.policy(beta, params["offset"])
    return models


def _batch(records, day, task, profile, seed, tape, model):
    worker, policies = model[0][profile]
    paths, summary = {}, []
    for name in learning.POLICIES:
        rows, trace, quota = desk.replay(records, profile, task, tape, worker, policies[name])
        paths[name] = {r["vessel"]: r["path"] for r in rows}
        summary.append(dict(day=day, task=task, profile=profile, seed=seed, tape=tape, policy=name,
                            quota=quota, **totals(rows), slots=sum(t[2] > 0 for t in trace),
                            mandatory=sum(t[3] for t in trace),
                            batches=sum(t[3] > 1 for t in trace),
                            swaps=sum(t[4] > 0 for t in trace),
                            last_call=max(t[0] for t in trace if t[4] != desk.DEFER)))
    anchor = paths[learning.POLICIES[-1]]
    for r in summary:
        r["changed"] = sum(paths[r["policy"]][k] != path for k, path in anchor.items())
    return summary


def run(output, *, folder=ROOT, smoke=False, trained=None):
    if output.exists():
        raise FileExistsError(output)
    if smoke:
        models = _fit(smoke=True, folder=folder)
        days, seeds, tapes = data.VALID, SEEDS[:1], TAPES[:1]
    else:
        models = verify(folder, trained)
        days, seeds, tapes = data.DAYS, SEEDS, TAPES
    output.mkdir(parents=True)
    rows = []
    for day in days:
        records = data.load(day, folder / "cases")
        if smoke:
            start = min(len(records) // 2, 180)
            records = records[start:start + 200]
        for t, p, s, f in product(TASKS, desk.PROFILES, seeds, tapes):
            rows.extend(_batch(records, day, t, p, s, f, models[t, s]))
        print(f"Closed {day} with {len(records)} ships", flush=True)
    for task, profile in product(TASKS, desk.PROFILES):
        path = output / f"runs-{task}-{profile}.csv"
        with path.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(r for r in rows if r["task"] == task and r["profile"] == profile)
    result = metrics.summarize(rows, days, TASKS, desk.PROFILES, seeds, tapes,
                               learning.POLICIES, 100 if smoke else DRAWS)
    with (output / "report.json").open("x", encoding="utf-8", newline="") as f:
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", type=Path)
    mode.add_argument("--output", type=Path)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        if args.smoke:
            parser.error("Smoke is development-only")
        spec = protocol(args.folder)
        save_lock(args.freeze, args.folder, spec, _fit(folder=args.folder))
    else:
        run(args.output, folder=args.folder, smoke=args.smoke)
