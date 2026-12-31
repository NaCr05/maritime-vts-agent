"""Freeze before blind extraction. Replay on six operating rules plus a legacy control."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from ..concurrent.data import digest
from ..scheduling import benchmark as previous
from ..traffic.benchmark import write
from ..world.data import _read as read
from . import control as c, data, fit, flow, metrics as m, model, split

ROOT = fit.ROOT
DAYS, SEEDS, TAPES = split.DAYS, c.SEEDS, c.TAPES
VALID_TAPES = (609,)
PROFILES, TASKS, MODES = m.PROFILES, m.TASKS, m.MODES
write_rows = previous.write_rows


def read_rows(path):
    names = ("mode", "day", "task", "profile", "policy")
    real = ("information", "congestion", "idle")
    with path.open(encoding="utf8", newline="") as f:
        return [{k: v if k in names else float(v) if k in real or k.startswith("roc_") else int(v)
                 for k, v in row.items()} for row in csv.DictReader(f)]


def protocol(folder=ROOT):
    base = Path(__file__).resolve().parent.parent
    deps = ["nprank/rank.py", "traffic/prior.py", "traffic/env.py", "recurrent/encoder.py",
            "stream/env.py", "stream/prepare.py", "stream/data.py", "scheduling/metrics.py",
            "scheduling/recall.py", "scheduling/data.py", "exchange/gru.py",
            "exchange/ingest.py", "preference/ingest.py", "traffic/train.py"]
    deps += ["belief/"+p.name for p in (base/"belief").glob("*.py")]
    files = sorted((folder / "weights").glob("*.json"))
    if len(files) != 25:
        raise ValueError("Incomplete checkpoint")
    return dict(sources={k: digest(base/k) for k in deps}, dev=digest(data.DATA/"dev.json"),
                weights={p.name: digest(p) for p in files}, train=list(split.TRAIN),
                calibrate=list(split.CAL), policy=list(split.LEARN), validate=list(split.VALID),
                blind=list(DAYS), tasks=list(TASKS), profiles=PROFILES, modes=list(MODES),
                policies=list(m.POLICIES), contrasts=[list(v) for v in m.PAIRS],
                seeds=list(SEEDS), tapes=list(TAPES), validation_tapes=list(VALID_TAPES),
                target=m.TARGET, draws=m.DRAWS, bootstrap_seed=m.BOOTSTRAP_SEED,
                primary="Day, rl minus adaptive. Both actual recalls >=90%, lower actual new FPR "
                        "and delay, no increase in new FNR, background FNR, FPR or delay. "
                        "Identical service every tick. Pooled, date, trial, UTC-day 95% bounds.",
                secondary="Also lower matched FPR and protect matched background errors. "
                          "Evaluate rush separately. No selection on held-out data.")


def fitted(folder):
    path = folder/"weights"
    models = fit.load(path)
    actors = {}
    for t,p,s in product(TASKS, PROFILES, SEEDS):
        file = read(path / f"{t}-{p}-{s}.json")
        if (file["seed"] != s or file["source"] != digest(c.__file__)
                or file["classifier"] != digest(path / f"{t}-{p}.json")):
            raise ValueError("Wrong policy or dependency")
        actors[t,p,s] = c.actors(c.restore(s, file))
    return *models, actors


def evaluate(panel, date, mode, models, seeds, tapes, auditor=None):
    _, tables, laws, heads, actors = models
    for t,p,h in product(TASKS, PROFILES, tapes):
        tape = [int(date.replace("-", "")), h]
        cache = {}
        for seed in seeds:
            actions = actors[t,p,seed]
            for a in m.POLICIES:
                actor = actions.get(a, flow.SUPERVISED)
                key = actor.tobytes()
                if key not in cache:
                    row, path = flow.rollout(panel, t, p, tape, tables[t], laws[t], actor,
                                             trace=auditor is not None)
                    if auditor is not None:
                        auditor(panel, t, p, tape, tables[t], laws[t], row, path, actor=actor)
                    cache[key] = row, path, {}
                row, path, values = cache[key]
                name = a if a in ("legacy", "erm", "dro") else "adaptive"
                if name not in values:
                    pred = model.classify(panel, t, path, heads[t,p], name)
                    values[name] = flow.evaluate(panel.day, t, row, path, *pred)
                yield dict(mode=mode, task=t, profile=p, day=date, seed=seed, tape=h, policy=a,
                           **values[name])


def _batch(args):
    models, d, z, seeds, tapes, audit = args
    group = fit.panel(d,z,models[0])
    rows = list(evaluate(group,d,z,models,seeds,tapes,audit))
    print("Replayed", d,z,len(group.day.arrival),int(group.day.scored.sum()),len(rows),flush=True)
    return rows, audit.count if audit else 0


def replay(models, days, seeds, tapes, auditor=None, workers=1):
    rows = []
    jobs = [(models,d,z,seeds,tapes,Audit() if auditor is not None else None)
            for d,z in product(days, MODES)]
    if workers == 1:
        batches = list(map(_batch, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            batches = list(pool.map(_batch, jobs))
    for batch, count in batches:
        rows.extend(batch)
        if auditor is not None:
            auditor.count += count
    return rows


def freeze(folder=ROOT, auditor=None, workers=1):
    path = folder/"lock.json"
    if path.exists() or (folder/"validation.csv").exists():
        raise FileExistsError(folder)
    spec = protocol(folder)
    models = fitted(folder)
    rows = replay(models, split.VALID, SEEDS, VALID_TAPES, auditor, workers)
    summary = m.summarize(rows, split.VALID, SEEDS, VALID_TAPES)
    if spec != protocol(folder):
        raise ValueError("Study changed while validating")
    write_rows(folder/"validation.csv", rows)
    write(folder/"validation.json", summary)
    write(path, dict(spec, validation=digest(folder/"validation.csv"),
                     validation_summary=digest(folder/"validation.json")))
    read_lock(folder)


def read_lock(folder=ROOT):
    if read(folder/"lock.json") != dict(protocol(folder), validation=digest(folder/"validation.csv"),
                                       validation_summary=digest(folder/"validation.json")):
        raise ValueError("Changed study after freeze")
    return fitted(folder)


def run(output, smoke=False, auditor=None, folder=ROOT, workers=1):
    models = read_lock(folder)
    days, seeds, tapes = (split.VALID[:2], SEEDS[:1], TAPES[:1]) if smoke else (DAYS, SEEDS, TAPES)
    output.mkdir(parents=True)
    rows = replay(models, days, seeds, tapes, auditor, workers)
    summary = m.summarize(rows, days, seeds, tapes, 100 if smoke else m.DRAWS)
    for z,t,p in product(MODES,TASKS,PROFILES):
        write_rows(output/f"runs-{z}-{t}-{p}.csv",
                   [r for r in rows if (r["mode"],r["task"],r["profile"]) == (z,t,p)])
    write(output/"report.json",summary)
    print("Total", len(rows)//len(m.POLICIES), "groups and", len(rows), "runs")


class Audit:
    def __init__(self):
        self.count = 0

    def __call__(self,*args,**kwargs):
        from docs.belief.ledger import check
        check(*args, **kwargs)
        self.count += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--output", type=Path)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    audit = Audit() if args.audit else None
    if args.freeze:
        if args.smoke:
            parser.error("Only smoke-test replays")
        freeze(args.folder, audit, args.workers)
    else:
        run(args.output, args.smoke, audit, args.folder, args.workers)
    if audit:
        print("Audited",audit.count,"distinct schedules")
