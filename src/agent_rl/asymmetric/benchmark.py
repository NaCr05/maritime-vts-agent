"""Freeze dev-only risk decisions and run controlled and online AIS replays."""
import argparse
import csv
from itertools import product
from pathlib import Path

from ..exchange import baseline
from ..listwise import benchmark as previous
from ..preference import desk
from . import data, forward, metrics, ranking, replay, stopping, train

ROOT = data.DATA.parent
TASKS, SEEDS, TAPES = previous.TASKS, previous.SEEDS, previous.TAPES
DRAWS = 10000
STUDIES = {"retrospective": data.DAYS, "forward": forward.DAYS}


def protocol(folder):
    base = Path(__file__).resolve().parents[1]
    sources = previous.protocol(previous.ROOT)["sources"]
    for path in sorted((base / "asymmetric").glob("*.py")):
        sources[path.relative_to(base).as_posix()] = data.digest(path)
    return dict(sources=sources, dev_sha256=data.digest(folder / "cases/dev.json"),
                previous_lock=data.digest(previous.ROOT / "lock.json"),
                train=list(data.TRAIN), validation=list(data.VALID),
                studies={k: list(v) for k, v in STUDIES.items()},
                seeds=list(SEEDS), tapes=list(TAPES), validation_tapes=list(train.previous.VALID_TAPES),
                tasks=list(TASKS), profiles={k: list(v) for k, v in desk.PROFILES.items()},
                policies=list(train.POLICIES), focal=train.POLICIES[-1], tracks=list(replay.TRACKS),
                primary="matched listwise_risk vs soft_risk, each setting and cohort separately",
                voluntary="original non-mandatory calls, paced ceiling round-half-up(0.75 issued), "
                          "offline matched at minimum paced count within each paired group",
                risk=dict(clear=list(stopping.CLEAR), alert=list(stopping.ALERT),
                          support=stopping.SUPPORT, z=stopping.Z,
                          rule="paced greedy, misses no higher per validation day, pooled FP and ticks no higher"),
                soft=dict(temperature=ranking.TEMPERATURE, epochs=ranking.EPOCHS, width=ranking.WIDTH,
                          offsets=list(train.previous.OFFSETS)),
                draws=DRAWS, bootstrap_seed=metrics.BOOTSTRAP_SEED, cluster="paired UTC days",
                stable="strict reductions in FNR, FPR and delay, non-increasing loss and equal spend "
                       "for pooled, upper CI, all days and all seed-tape pairs")


def _path(folder, task, seed):
    return folder / "weights" / f"{task}-{seed}.json"


def freeze(folder=ROOT, *, parent=None, calibrated=None):
    """Do not inspect either set of blind releases while fitting."""
    if (folder / "lock.json").exists():
        raise FileExistsError(folder)
    spec = protocol(folder)
    data._check_dev(folder / "cases")
    old = previous.read_lock()
    training, valid = previous._panels(previous.ROOT, False)
    if calibrated is None and parent is None:
        parent = baseline.restore()
    (folder / "weights").mkdir()
    fits = []
    for task, seed in product(TASKS, SEEDS):
        entries = {}
        for profile in desk.PROFILES:
            if calibrated is None:
                worker = parent[task, seed][1][profile].act
                archived = old[task, seed][profile]
                model = train.learn(training, task, seed, profile, worker, archived)
                weights, info = train.calibrate(valid, task, profile, worker, archived, model)
            else:
                weights, info = calibrated[task, seed, profile]
            entries[profile] = dict(weights=weights, calibration=info)
            print("Frozen", task, seed, profile, weights["cuts"], weights["offset"], flush=True)
        path = _path(folder, task, seed)
        previous._write(path, entries)
        fits.append(dict(task=task, seed=seed, sha256=data.digest(path)))
    if spec != protocol(folder):
        raise ValueError("Changed protocol")
    previous._write(folder / "lock.json", dict(spec, fits=fits))
    read_lock(folder)


def check_fit(entry, old):
    w, info = entry["weights"], entry["calibration"]
    selected = train.select(info["gates"])
    choice = info["gates"][selected]
    history = info["history"]
    index = train.previous.select(history, match=True)
    if (selected != info["choice"] or w["cuts"] != [choice["clear"], choice["alert"]]
            or len(choice["days"]) != len(data.VALID)
            or [r["parameter"] for r in history] != list(train.previous.OFFSETS)
            or history[index]["parameter"] != info["offset"] or w["offset"] != info["offset"]
            or len(w["table"]) != info["supported"] or not info["waits"]
            or any(w["soft"][k] != old["networks"]["listwise"][k] for k in ("mean", "scale"))):
        raise ValueError("Wrong calibration or training features")
    for _, (n, errors, upper, _) in w["table"]:
        if n < stopping.SUPPORT or upper != round(stopping.upper(errors, n), 8):
            raise ValueError("Invalid empirical risk")


def read_lock(folder=ROOT):
    lock = data._read(folder / "lock.json")
    fits = lock.pop("fits")
    if [(f["task"], f["seed"]) for f in fits] != list(product(TASKS, SEEDS)) or lock != protocol(folder):
        raise ValueError("Changed study or model grid")
    data._check_dev(folder / "cases")
    old = previous.read_lock()
    result = {}
    for f in fits:
        key = f["task"], f["seed"]
        path = _path(folder, *key)
        if data.digest(path) != f["sha256"]:
            raise ValueError("Changed risk or ranking weights")
        entries = data._read(path)
        if set(entries) != set(desk.PROFILES):
            raise ValueError("Missing budget")
        result[key] = {}
        for p, entry in entries.items():
            check_fit(entry, old[key][p])
            result[key][p] = entry["weights"]
    return result


def _batch(group, day, task, profile, seed, tape, base, rules):
    by_mode = replay.compare(group, profile, task, tape, base, rules)
    for mode, arms in by_mode.items():
        for name, (rows, ledger, active) in arms.items():
            yield mode, dict(day=day, task=task, profile=profile, seed=seed, tape=tape,
                             policy=name, **train.fleet.totals(rows), **ledger,
                             **replay.diagnostics(rows), voluntary_slots=".".join(map(str, active)))


def _export(output, study, mode, rows):
    for task, profile in product(TASKS, desk.PROFILES):
        path = output / f"{study}-{mode}-{task}-{profile}.csv"
        with path.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(r for r in rows if (r["task"], r["profile"]) == (task, profile))


def evaluate(panels, study, output, rules, *, smoke=False):
    seeds, tapes = (SEEDS[:1], TAPES[:1]) if smoke else (SEEDS, TAPES)
    results = {mode: [] for mode in replay.TRACKS}
    for day, group in panels.items():
        for task, p, seed, tape in product(TASKS, desk.PROFILES, seeds, tapes):
            for mode, row in _batch(group, day, task, p, seed, tape, *rules[task, seed, p]):
                results[mode].append(row)
        print("Closed", study, day, len(group), flush=True)
    reports = {}
    for mode, rows in results.items():
        reports[mode] = metrics.summarize(rows, tuple(panels), TASKS, desk.PROFILES,
                                          seeds, tapes, train.POLICIES, 100 if smoke else DRAWS,
                                          matched=mode == "matched")
        _export(output, study, mode, rows)
    return reports


def schedulers(folder, parent=None, *, smoke=False):
    fitted = read_lock(folder)
    old = previous.read_lock()
    parent = baseline.restore(smoke=smoke) if parent is None else parent
    rules = {}
    for task, seed, profile in product(TASKS, SEEDS[:1] if smoke else SEEDS, desk.PROFILES):
        worker = parent[task, seed][1][profile].act
        rules[task, seed, profile] = worker, train.restore(
            worker, old[task, seed][profile], fitted[task, seed][profile])
    return rules


def run(output, *, folder=ROOT, parent=None, smoke=False):
    if output.exists():
        raise FileExistsError(output)
    rules = schedulers(folder, parent, smoke=smoke)
    output.mkdir(parents=True)
    studies = {}
    for study, days in ({"development": data.VALID} if smoke else STUDIES).items():
        load = forward.load if study == "forward" else data.load
        panels = {d: load(d, folder / "cases") for d in days}
        if smoke:
            panels = {d: g[:200] for d, g in panels.items()}
        studies[study] = evaluate(panels, study, output, rules, smoke=smoke)
    previous._write(output / "report.json", dict(studies=studies))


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
            parser.error("A smoke run cannot create a release")
        freeze(args.folder)
    else:
        run(args.output, folder=args.folder, smoke=args.smoke)
