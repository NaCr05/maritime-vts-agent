"""Freeze the scorer, schedulers and guard. Recompute each intervention from arrival."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from ..recurrent import encoder
from ..scheduling import benchmark as prev, env
from ..traffic import prior
from . import control as c, history, metrics as m, rank, source

ROOT = Path(__file__).resolve().parents[3] / "docs/nprank"
DAYS, SEEDS, TAPES = source.DAYS, c.SEEDS, c.TAPES
TASKS, PROFILES = rank.TASKS, rank.PROFILES
VAL_TAPES = (611, 613)
digest, read, write = prev.data.digest, prev.data._read, prev.write


def protocol():
    directory = Path(__file__).parent
    return dict(sources={p.name: digest(p) for p in directory.glob("*.py")},
                exchange={p: digest(directory.parent / "exchange" / p)
                          for p in ("ingest.py", "source.py")},
                parent=digest(prev.ROOT / "lock.json"),
                prior_holdout=digest(prev.ROOT / "cases/blind.json"),
                training=list(rank.TRAIN), calibration=list(rank.CAL),
                policy_updates=list(rank.LEARN), validation=list(rank.VALID),
                blind=list(DAYS), counts=list(source.COUNTS), target=env.TARGET,
                alpha=rank.ALPHA, delta_per_group=rank.DELTA, profiles=PROFILES,
                seeds=list(SEEDS), tapes=list(TAPES), validation_tapes=list(VAL_TAPES),
                policies=list(m.POLICIES), pairs=[list(x) for x in m.PAIRS],
                draws=m.DRAWS, bootstrap_seed=m.BOOTSTRAP_SEED,
                primary="joint vs np on identical service. Lower matched FPR and delay, no increase "
                        "in background errors or delay or either group's fixed-cutoff errors. "
                        "Pooled, by date, by seed/tape and upper 95 percent limits.",
                secondary="guard vs np. Gate uses seven earlier days and one-sided 99% limits.",
                interventions="query, stop, joint, np. Rerun complete queues with shared faults.",
                hours="01:00-03:00 UTC plus 30 min buffer, common exchange coverage checks")


def files(folder):
    weights = [f"weights/rank-{a}-{p}.json" for a, p in product(TASKS, PROFILES)]
    weights += [f"weights/{a}-{p}-{s}.json" for a, p, s in product(TASKS, PROFILES, SEEDS)]
    return {name: digest(folder / name) for name in weights}


def fitted(folder):
    shared, tables, prior_models, cuts, _ = prev.read_lock()
    params, heads = {}, {}
    for task, p in product(TASKS, PROFILES):
        heads[task, p] = c.classifiers(folder / "weights", task, p)
        sha = digest(folder / "weights" / f"rank-{task}-{p}.json")
        for seed in SEEDS:
            key = task, p, seed
            original = prior_models[key]
            ref = original["supervised"]
            fit = read(folder / "weights" / f"{task}-{p}-{seed}.json")
            if fit["source"] != digest(c.__file__) or fit["classifier"] != sha or fit["seed"] != seed:
                raise ValueError("Mismatched scheduler or classifier")
            model = c.restore(fit, seed, ref, original["robust"])
            params[key] = dict(np=ref, greedy=ref, joint=model,
                               query=c.intervene(ref, model, True, False),
                               stop=c.intervene(ref, model, False, True))
    return shared, tables, params, cuts, heads


def prepare(day, shared, folder=ROOT):
    if day in rank.VALID:
        return rank.panel(day, shared)
    from . import data
    return encoder.encode(prior.prepare(data.load(day, folder / "cases")), shared)


def changes(path, baseline, mask):
    """Count changed service slots even with identical total spend."""
    swapped = 0
    orig = {r[0]: set(r[2]) for r in baseline.ledger}
    for now, grants, bought, *_ in path.ledger:
        before = orig.pop(now, set())
        if grants != len(before):
            raise ValueError("Different service timing")
        if grants:
            swapped += len(set(bought) - before)
    if any(orig.values()):
        raise ValueError("Missing service")
    diff = path.stop - baseline.stop
    return dict(shifted_queries=swapped, earlier=int((diff[mask] < 0).sum()),
                later=int((diff[mask] > 0).sum()), full_earlier=int((diff < 0).sum()),
                full_later=int((diff > 0).sum()))


def evaluate(group, day, fitted_models, seeds, tapes, *, gate=False, audit=None):
    _, tables, params, cuts, heads = fitted_models
    for task, p, h in product(TASKS, PROFILES, tapes):
        key = [int(day.replace("-", "")), h]
        reference, cache = None, {}
        names = ("np", "joint") if gate else m.POLICIES
        for seed, policy in product(seeds, names):
            model = params[task, p, seed]["np" if policy in ("old", "ce") else policy]
            greedy = policy == "greedy"
            tag = greedy, *(w.tobytes() for w in model)
            if tag not in cache:
                row, path = env.rollout(group, task, p, key, tables[task], model, cuts[task, p],
                                        trace=True, greedy=greedy)
                if reference is None:
                    if policy not in ("np", "old"):
                        raise ValueError("Must replay the baseline before interventions")
                    reference = path
                row.update(changes(path, reference, group.day.scored))
                if audit is not None:
                    audit(group, task, p, key, cuts[task, p], row, path)
                cache[tag] = row, path, {"old": row}
            row, path, results = cache[tag]
            name = policy if policy in ("ce", "old") else "np"
            if name not in results:
                spec = heads[task, p][name]
                value, updated = c.classify(group, task, row, path, spec, ledger=audit is not None)
                if audit is not None:
                    audit.classified(group, task, p, key, value, path, updated, spec)
                results[name] = value
            yield dict(task=task, profile=p, day=day, seed=seed, tape=h, policy=policy, **results[name])


def decisions(rows):
    axes = product(TASKS, PROFILES, SEEDS, rank.VALID, VAL_TAPES, ("np", "joint"))
    index = {(r["task"], r["profile"], r["seed"], r["day"], r["tape"], r["policy"]):
             m.fraction(r) for r in rows}
    if len(index) != len(rows) or set(index) != set(axes):
        raise ValueError("Missing validation pair")
    choices = []
    for task, p, s in product(TASKS, PROFILES, SEEDS):
        arms = [np.array([[index[task, p, s, d, h, a] for h in VAL_TAPES] for d in rank.VALID])
                for a in ("joint", "np")]
        choices.append(dict(task=task, profile=p, seed=s, **m.paired(*arms, gate=True)))
    return choices


def freeze(folder=ROOT, audit=None):
    path = folder / "lock.json"
    validation = folder / "validation.csv"
    if path.exists() or validation.exists():
        raise FileExistsError(folder)
    spec = dict(protocol(), files=files(folder))
    models = fitted(folder)
    rows = []
    for d in rank.VALID:
        panel = prepare(d, models[0], folder)
        rows.extend(evaluate(panel, d, models, SEEDS, VAL_TAPES, gate=True, audit=audit))
        print("Checked validation", d, len(rows), flush=True)
    choices = decisions(rows)
    if spec != dict(protocol(), files=files(folder)):
        raise ValueError("Changed protocol during freeze")
    prev.write_rows(validation, rows)
    write(path, dict(spec, choices=choices, validation_sha256=digest(validation)))
    read_lock(folder)
    print("Accepted", sum(x["accept"] for x in choices), "of", len(choices), flush=True)


def read_lock(folder=ROOT):
    lock = read(folder / "lock.json")
    choices = lock.pop("choices")
    path = folder / "validation.csv"
    if lock != dict(protocol(), files=files(folder), validation_sha256=digest(path)):
        raise ValueError("Study freeze changed")
    approved = {}
    models = fitted(folder)
    for x, y in zip(choices, decisions(prev.read_rows(path)), strict=True):
        if any(x[k] != y[k] for k in ("task", "profile", "seed", "accept")):
            raise ValueError("Changed guard")
        for k in ("delta", "upper"):
            if any(not np.isclose(y[k][f], x[k][f], atol=1e-11, rtol=1e-10) for f in m.FIELDS):
                raise ValueError("Changed risk bound")
        key = x["task"], x["profile"], x["seed"]
        approved[key] = x["accept"]
        params = models[2][key]
        params["guard"] = params["joint" if x["accept"] else "np"]
    return models, approved


def run(output, folder=ROOT, *, smoke=False, audit=None):
    models, choices = read_lock(folder)
    days, seeds, tapes = DAYS, SEEDS, TAPES
    if smoke:
        days, seeds, tapes = rank.VALID[:2], SEEDS[:1], TAPES[:1]
    output.mkdir(parents=True)
    rows = []
    for d in days:
        group = prepare(d, models[0], folder)
        batch = list(evaluate(group, d, models, seeds, tapes, audit=audit))
        rows.extend(batch)
        print("Replayed", d, len(group.day.arrival), int(group.day.scored.sum()), len(batch), flush=True)
    report = m.summarize(rows, days, seeds, tapes, choices, 100 if smoke else m.DRAWS)
    for task, p in product(TASKS, PROFILES):
        prev.write_rows(output / f"runs-{task}-{p}.csv",
                        [r for r in rows if (r["task"], r["profile"]) == (task, p)])
    write(output / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--output", type=Path)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    auditor = None
    if args.audit:
        from docs.nprank.verify import Ledger
        auditor = Ledger()
    if args.freeze:
        if args.smoke:
            parser.error("Smoke applies only to replay")
        freeze(args.folder, audit=auditor)
    else:
        run(args.output, args.folder, smoke=args.smoke, audit=auditor)
    if auditor:
        print("Audited", auditor.count, "schedules and", auditor.scores, "new readouts")
