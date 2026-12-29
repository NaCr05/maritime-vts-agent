"""Freeze the learned dynamics and prices, then replay new full UTC days."""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from ..traffic import benchmark as old, env as original, prior, train as parent
from . import controller as c, data, encoder, env, metrics, train

ROOT = data.DATA.parent
TASKS, SEEDS, TAPES = old.TASKS, parent.SEEDS, parent.TAPES
DRAWS = 10000


def protocol(folder):
    root = Path(__file__).resolve().parents[1]
    paths = list((root / "recurrent").glob("*.py")) + list((root / "traffic").glob("*.py"))
    paths.extend([root / "exchange/gru.py", root / "preference/metrics.py"])
    return dict(sources={p.relative_to(root).as_posix(): data.digest(p) for p in paths},
                dev_sha256=data.digest(folder / "cases/dev.json"),
                train_masks=data.digest(folder / "cases/train_masks.json"),
                parent=data.digest(old.ROOT / "lock.json"),
                train=list(data.TRAIN), validation=list(data.VALID), blind=list(data.DAYS),
                tasks=list(TASKS), profiles=env.PROFILES, seeds=list(SEEDS),
                tapes=list(TAPES), validation_tapes=list(parent.VALID_TAPES),
                policies=list(train.POLICIES), epochs=train.EPOCHS,
                grid=[list(x) for x in train.GRID], limits=list(train.LIMITS),
                step=train.STEP, maximum=train.MAX_DUAL, lambda_gae=parent.LAMBDA,
                bootstrap_seed=metrics.BOOTSTRAP_SEED, draws=DRAWS, cluster="paired UTC day",
                primary="rec_dual minus rec_soft, by task and budget. Strictly lower unseen FNR, "
                        "FPR and delay, background FNR and FPR non-inferior, total fleet "
                        "loss non-inferior and identical spend. Pooled, upper 95 percent limits, "
                        "every date and every seed/tape pair must all pass.")


def _files():
    yield "encoder.json"
    for task, p in product(TASKS, env.PROFILES):
        yield f"{task}-{p}.json"
        for seed in SEEDS:
            yield f"{task}-{p}-{seed}.json"


def prepare(days, model, folder):
    return [encoder.encode(prior.prepare(data.load(day, folder / "cases")), model) for day in days]


def _reference(calibration):
    return c.initial(0, train.GRID[calibration["choice"]])


def freeze(folder=ROOT):
    spec = protocol(folder)
    path = folder / "weights"
    if (folder / "lock.json").exists():
        raise FileExistsError(folder)
    tables, _ = old.read_lock()
    path.mkdir()
    shared = encoder.fit()
    old.write(path / "encoder.json", shared)
    training = prepare(data.TRAIN, shared, folder)
    valid = prepare(data.VALID, shared, folder)
    for task, p in product(TASKS, env.PROFILES):
        table = tables[task]
        soft = train.calibrate(valid, task, p, table)
        old.write(path / f"{task}-{p}.json", soft)
        print("Calibrated", task, p, soft["choice"], flush=True)
        ref = train.references(training, task, p, table, _reference(soft))
        for seed in SEEDS:
            entries = {}
            for name in train.LEARN:
                entry = train.learn(training, valid, task, p, table, soft, ref, name, seed)
                entries[name] = entry
                selected = entry["history"][entry["choice"]]
                print("Fitted", task, p, seed, name, entry["choice"] + 1,
                      selected["feasible"], flush=True)
            old.write(path / f"{task}-{p}-{seed}.json", entries)
    if protocol(folder) != spec:
        raise ValueError("Protocol changed during training")
    old.write(folder / "lock.json", dict(spec, models={f: data.digest(path / f) for f in _files()}))
    read_lock(folder)


def restore(entry, name, target, seed):
    history, steps = entry["history"], entry["steps"]
    if len(history) != train.EPOCHS or entry["choice"] != train.choose(history, target):
        raise ValueError("Changed checkpoint")
    prices = np.zeros(4)
    expected = [pair.tolist() for epoch in range(train.EPOCHS)
                for pair in np.random.default_rng([seed, epoch]).permutation(len(data.TRAIN)).reshape(-1, 2)]
    if [s["pair"] for s in steps] != expected:
        raise ValueError("Wrong schedule")
    for s in steps:
        gap = np.asarray(s["gap"])
        if gap.shape != (4,) or not (np.abs(gap) <= 1).all():
            raise ValueError("Invalid risk gaps")
        if name != "rec_ac":
            prices = np.clip(prices + train.STEP * gap, 0., train.MAX_DUAL)
        if not np.allclose(s["prices"], prices, rtol=0., atol=1e-12):
            raise ValueError("Inconsistent multiplier history")
    for item in history:
        if (item["feasible"] != train.eligible(item["metrics"], target)
                or np.shape(item["actor"]) != (3, c.WIDTH)
                or np.shape(item["memory"]) != (c.DESK + c.HIDDEN, c.HIDDEN)
                or np.shape(item["critic"]) != (c.DESK + c.HIDDEN,)
                or not all(np.isfinite(item[k]).all() for k in ("actor", "memory", "critic"))):
            raise ValueError("Invalid recurrent checkpoint")
    best = history[entry["choice"]]
    return (np.asarray(best["actor"]), np.asarray(best["memory"])), best["feasible"]


def read_lock(folder=ROOT):
    spec = data._read(folder / "lock.json")
    files = spec.pop("models")
    if spec != protocol(folder) or set(files) != set(_files()):
        raise ValueError("Changed recurrent protocol")
    fit = folder / "weights"
    for name, sha in files.items():
        if data.digest(fit / name) != sha:
            raise ValueError("Changed model")
    tables, actors = old.read_lock()
    shared = data._read(fit / "encoder.json")
    for task, p in product(TASKS, env.PROFILES):
        soft = data._read(fit / f"{task}-{p}.json")
        if (len(soft["candidates"]) != len(train.GRID)
                or train.select_soft(soft["candidates"]) != soft["choice"]):
            raise ValueError("Bad calibration")
        target = soft["candidates"][soft["choice"]]
        for seed in SEEDS:
            models = actors[task, p, seed]
            models["rec_soft"] = _reference(soft)
            entries = data._read(fit / f"{task}-{p}-{seed}.json")
            if set(entries) != set(train.LEARN):
                raise ValueError("Missing ablation")
            for name in train.LEARN:
                models[name], ok = restore(entries[name], name, target, seed)
                if name == "rec_dual":
                    models["guard"] = models[name] if ok else models["rec_soft"]
    return shared, tables, actors


def evaluate(panel, day, tables, actors, seeds, tapes, audit=None):
    for task, p, tape in product(TASKS, env.PROFILES, tapes):
        observed = {}
        key = [int(day.replace("-", "")), tape]
        for seed, name in product(seeds, train.POLICIES):
            model = actors[task, p, seed][name]
            classic = name in ("soft", "actor_critic")
            cache = (model.tobytes(),) if classic else tuple(w.tobytes() for w in model)
            if cache not in observed:
                run, group = (original.rollout, panel.day) if classic else (env.rollout, panel)
                result = run(group, task, p, key, tables[task], model, trace=audit is not None)
                if audit is not None:
                    result, path = result
                    audit(panel.day, task, p, key, result, path)
                observed[cache] = result
            yield dict(task=task, profile=p, day=day, seed=seed, tape=tape, policy=name,
                       **observed[cache])


def run(output, folder=ROOT, *, smoke=False, audit=None):
    shared, tables, actors = read_lock(folder)
    days, seeds, tapes = data.DAYS, SEEDS, TAPES
    if smoke:
        days, seeds, tapes = data.VALID, seeds[:1], tapes[:1]
    output.mkdir(parents=True)
    rows = []
    for d in days:
        panel = prepare([d], shared, folder)[0]
        batch = list(evaluate(panel, d, tables, actors, seeds, tapes, audit))
        rows.extend(batch)
        print("Replayed", d, len(panel.day.arrival), int(panel.day.scored.sum()), len(batch), flush=True)
    report = metrics.summarize(rows, days, TASKS, env.PROFILES, seeds, tapes, train.POLICIES,
                               100 if smoke else DRAWS)
    for task, p in product(TASKS, env.PROFILES):
        with (output / f"runs-{task}-{p}.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(r for r in rows if (r["task"], r["profile"]) == (task, p))
    old.write(output / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--output", type=Path)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        if args.smoke or args.audit:
            parser.error("Freeze cannot replay or audit cases")
        freeze(args.folder)
    else:
        audit = None
        if args.audit:
            from docs.traffic.verify import check_path as audit
        run(args.output, args.folder, smoke=args.smoke, audit=audit)
