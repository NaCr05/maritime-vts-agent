"""Freeze schedules before revealing new files. Reuse identical deterministic paths."""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from ..recurrent import benchmark as old, controller as c, encoder
from ..traffic import prior
from . import data, env, metrics, train as t

ROOT = data.DATA.parent
GATE_TAPES = (617, 619)
write = old.old.write


def protocol(folder):
    code = Path(__file__).parent
    return dict(sources={p.name: data.digest(p) for p in code.glob("*.py")},
                parent=data.digest(old.ROOT / "lock.json"), gate=data.digest(folder / "cases/gate.json"),
                fit=list(old.data.TRAIN), calibration=list(old.data.VALID),
                validation=list(data.GATE), blind=list(data.DAYS), target=env.TARGET,
                tasks=list(t.TASKS), profiles=t.PROFILES, policies=list(t.POLICIES),
                seeds=list(t.SEEDS), training_replicas=t.REPLICAS, epochs=t.EPOCHS,
                gate_tapes=list(GATE_TAPES), tapes=list(t.TAPES), draws=metrics.DRAWS,
                bootstrap_seed=metrics.BOOTSTRAP_SEED, endpoints=list(metrics.LIMITS),
                primary="safe vs supervised. Also report robust before fallback. "
                        "Lower daily 90%-recall FPR and delay, no background FNR/FPR or delay "
                        "increase, neither group worse on fixed FNR/FPR. Identical service. "
                        "Require pooled, daily, seed/tape and paired UTC-day CI upper bounds.",
                gate_rule="paired one-sided 99% day bootstrap per seed, robust vs supervised")


def restore(entry, method):
    steps = entry["steps"]
    if len(steps) != t.EPOCHS * 3:
        raise ValueError("Incomplete fit")
    for i in range(0, len(steps), 3):
        if sorted(j for step in steps[i:i+3] for j in step["pair"]) != list(range(6)):
            raise ValueError("Incomplete epoch")
    for step in steps:
        weights = t.tail_weights(step["costs"], method != "mean")
        if weights.tolist() != step["weights"]:
            raise ValueError("Changed tail objective")
    actor, memory = (np.array(entry[k], float) for k in ("actor", "memory"))
    if (actor.shape != (2, c.WIDTH) or memory.shape != (c.DESK + c.HIDDEN, c.HIDDEN)
            or not np.isfinite(actor).all() or not np.isfinite(memory).all()):
        raise ValueError("Bad scheduling parameters")
    return actor, memory


def fitted(folder):
    shared, tables, previous = old.read_lock()
    params, cutoffs = {}, {}
    sources = t.snapshot()
    for task, p, seed in product(t.TASKS, t.PROFILES, t.SEEDS):
        key = task, p, seed
        spec = data._read(folder / "weights" / f"{task}-{p}-{seed}.json")
        if ((spec["task"], spec["profile"], spec["seed"]) != key
                or spec["sources"] != sources or set(spec["models"]) != set(t.LEARNED)):
            raise ValueError("Mismatched fit")
        threshold = spec["calibration"]["threshold"]
        if cutoffs.setdefault((task, p), threshold) != threshold or not 0 < threshold < 1:
            raise ValueError("All policies must share the calibrated cutoff")
        ref = t.frozen(previous[key]["rec_soft"])
        params[key] = dict(greedy=ref, supervised=ref, transfer=t.frozen(previous[key]["rec_dual"]))
        for method, entry in spec["models"].items():
            params[key][method] = restore(entry, method)
    return shared, tables, params, cutoffs


def prepare(day, shared, folder=ROOT):
    return encoder.encode(prior.prepare(data.load(day, folder / "cases")), shared)


def evaluate(panel, day, tables, params, cutoffs, seeds, tapes, *, gate=False, audit=None):
    for task, p, tape in product(t.TASKS, t.PROFILES, tapes):
        key = [int(day.replace("-", "")), tape]
        seen = {}
        names = ("supervised", "robust") if gate else t.POLICIES
        for seed, name in product(seeds, names):
            model = params[task, p, seed][name]
            greedy = name == "greedy"
            cache = greedy, *(w.tobytes() for w in model)
            if cache not in seen:
                cutoff = cutoffs[task, p]
                result = env.rollout(panel, task, p, key, tables[task], model, cutoff,
                                     greedy=greedy, trace=audit is not None)
                if audit is not None:
                    result, path = result
                    audit(panel, task, p, key, cutoff, result, path)
                seen[cache] = result
            yield dict(task=task, profile=p, day=day, seed=seed, tape=tape, policy=name,
                       **seen[cache])


def decisions(rows):
    index = {(r["task"], r["profile"], r["seed"], r["day"], r["tape"], r["policy"]):
             metrics.fraction(r) for r in rows}
    keys = set(product(t.TASKS, t.PROFILES, t.SEEDS, data.GATE, GATE_TAPES, ("supervised", "robust")))
    if set(index) != keys or len(index) != len(rows):
        raise ValueError("Missing or duplicate validation cases")
    choices = []
    for task, p, seed in product(t.TASKS, t.PROFILES, t.SEEDS):
        arms = [np.array([[index[task, p, seed, d, h, a] for h in GATE_TAPES] for d in data.GATE])
                for a in ("robust", "supervised")]
        choices.append(dict(task=task, profile=p, seed=seed, **metrics.paired(*arms, gate=True)))
    return choices


def write_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    text = ("task", "profile", "day", "policy")
    floats = ("congestion", "idle", "loss")
    with path.open(encoding="utf-8", newline="") as f:
        return [{k: v if k in text else float(v) if k in floats or k.startswith("roc_") else int(v)
                 for k, v in row.items()} for row in csv.DictReader(f)]


def files(folder):
    names = [f"weights/{a}-{b}-{s}.json" for a, b, s in product(t.TASKS, t.PROFILES, t.SEEDS)]
    return {name: data.digest(folder / name) for name in names + ["validation.csv"]}


def freeze(folder=ROOT, *, audit=None):
    spec = protocol(folder)
    if (folder / "lock.json").exists() or (folder / "validation.csv").exists():
        raise FileExistsError(folder)
    shared, tables, params, cutoffs = fitted(folder)
    rows = []
    for d in data.GATE:
        rows.extend(evaluate(prepare(d, shared, folder), d, tables, params, cutoffs,
                             t.SEEDS, GATE_TAPES, gate=True, audit=audit))
        print("Validated", d, len(rows), flush=True)
    choices = decisions(rows)
    if spec != protocol(folder):
        raise ValueError("Changed validation protocol")
    write_rows(folder / "validation.csv", rows)
    write(folder / "lock.json", dict(spec, files=files(folder), choices=choices))
    read_lock(folder)
    print("Accepted", sum(r["accept"] for r in choices), "of", len(choices), flush=True)


def read_lock(folder=ROOT):
    lock = data._read(folder / "lock.json")
    stored = lock.pop("choices")
    if lock != dict(protocol(folder), files=files(folder)):
        raise ValueError("Changed release or inputs")
    decisions_now = decisions(read_rows(folder / "validation.csv"))
    if len(stored) != len(decisions_now):
        raise ValueError("Missing validation decision")
    shared, tables, params, cutoffs = fitted(folder)
    choices = {}
    for row, saved in zip(decisions_now, stored, strict=True):
        key = row["task"], row["profile"], row["seed"]
        if any(saved[k] != row[k] for k in ("task", "profile", "seed", "accept")):
            raise ValueError("Invalid fallback")
        for k in ("delta", "upper"):
            for field in metrics.FIELDS:
                if not np.isclose(row[k][field], saved[k][field], rtol=1e-10, atol=1e-10):
                    raise ValueError("Changed risk bound")
        choices[key] = row["accept"]
        params[key]["safe"] = params[key]["robust" if row["accept"] else "supervised"]
    return shared, tables, params, cutoffs, choices


def _replay(item):
    # Each UTC day is a separate episode. A worker has no cross-day state.
    d, folder, smoke, audited = item
    shared, tables, params, cutoffs, _ = read_lock(folder)
    checker = None
    if audited:
        from docs.scheduling.verify import Ledger
        checker = Ledger()
    panel = prepare(d, shared, folder)
    seeds = t.SEEDS[:1] if smoke else t.SEEDS
    tapes = t.TAPES[:1] if smoke else t.TAPES
    rows = list(evaluate(panel, d, tables, params, cutoffs, seeds, tapes, audit=checker))
    return rows, checker.count if checker else 0


def run(output, folder=ROOT, *, smoke=False, audit=None, workers=1):
    shared, tables, params, cutoffs, choices = read_lock(folder)
    days, seeds, tapes = data.DAYS, t.SEEDS, t.TAPES
    if smoke:
        days, seeds, tapes = data.GATE[:2], seeds[:1], tapes[:1]
    output.mkdir(parents=True)
    rows = []
    def add(d, batch):
        rows.extend(batch)
        print("Replayed", d, batch[0]["full_n"], batch[0]["n"], len(batch), flush=True)

    if workers == 1:
        for d in days:
            panel = prepare(d, shared, folder)
            add(d, list(evaluate(panel, d, tables, params, cutoffs, seeds, tapes, audit=audit)))
    else:
        from concurrent.futures import ProcessPoolExecutor
        items = [(d, folder, smoke, audit is not None) for d in days]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for d, (batch, checked) in zip(days, pool.map(_replay, items), strict=True):
                if audit is not None:
                    audit.count += checked
                add(d, batch)
    result = metrics.summarize(rows, days, seeds, tapes, choices, 100 if smoke else metrics.DRAWS)
    for a, p in product(t.TASKS, t.PROFILES):
        write_rows(output / f"runs-{a}-{p}.csv", [r for r in rows if (r["task"], r["profile"]) == (a, p)])
    write(output / "report.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--output", type=Path)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--workers", type=int, default=1, choices=(1, 2, 3, 4))
    args = parser.parse_args()
    check = None
    if args.audit:
        from docs.scheduling.verify import Ledger
        check = Ledger()
    if args.freeze:
        if args.smoke or args.workers != 1:
            parser.error("Only replay supports --smoke and --workers")
        freeze(args.folder, audit=check)
    else:
        run(args.output, args.folder, smoke=args.smoke, audit=check, workers=args.workers)
    if check:
        print("Schedules audited", check.count)
