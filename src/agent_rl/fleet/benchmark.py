"""Freeze the old-date fit before admitting any new-date AIS panels."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from ..stream.data import Case, DATA as ARCHIVE, load
from ..stream.env import TASKS
from ..stream.policy import SEEDS
from .env import BUDGETS, SIZE, Fleet
from .metrics import report
from .policy import POLICIES, allocator, experiences, train_plans, workers
from .prepare import DAYS, PER_DAY

DATA = ARCHIVE.parent / "fleet"
TAPES = (29, 53, 83)
FIELDS = ("day", "task", "budget", "policy", "seed", "tape", "fleet", "position",
          "vessel", "target", "alert", "tick", "queries", "failures", "override",
          "loss", "before", "grant", "path")
DRAWS = 10000


def _hash(path):
    return sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def protocol():
    root = Path(__file__).resolve().parents[1]
    sources = [*sorted((root / "fleet").glob("*.py"))]
    sources.extend(root / "stream" / name for name in (
        "env.py", "data.py", "policy.py", "prepare.py", "risk.py"))
    return dict(days=list(DAYS), per_day=PER_DAY, size=SIZE, tasks=list(TASKS),
                budgets=list(BUDGETS), policies=list(POLICIES), seeds=list(SEEDS),
                tapes=list(TAPES), bootstrap_draws=DRAWS,
                primary="Budgets 2 and 4, each day and task against risk_sl and quota",
                stable="Positive lower paired 95% loss bounds and 15/15 loss wins on every primary contrast",
                simple="Budget 16 requires exact action path equality with risk_sl",
                attribution="Compare against myopic to isolate the future-budget term",
                code={p.relative_to(root).as_posix(): _hash(p) for p in sources},
                development={s: _hash(ARCHIVE / "cases" / f"{s}.csv") for s in ("train", "validation")})


def _fingerprints(plans):
    return {name: sha256(json.dumps(sorted(plan.decisions.items())).encode()).hexdigest()
            for name, plan in plans.items()}


def build(dev, task, seed):
    args = dev["train"], dev["validation"], task, seed
    plans = train_plans(experiences(*args))
    base, voi, rules = workers(*args)
    stamp = dict(task=task, seed=seed, rules=rules, decisions=_fingerprints(plans))
    return base, voi, plans, stamp


def freeze(path, *, retain=False):
    """Only January identifiers are used to fit both policy levels."""
    if path.exists():
        raise FileExistsError(path)
    dev = load()
    trained = {}
    lock = protocol()
    lock["fits"] = []
    for task in TASKS:
        for seed in SEEDS:
            base, voi, plans, stamp = build(dev, task, seed)
            if retain:
                trained[task, seed] = base, voi, plans, stamp
            lock["fits"].append(stamp)
            base.clear()
            voi.clear()
            print(f"Frozen {task} seed {seed}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        print(json.dumps(lock, indent=2), file=f)
    return trained


def read_panels(directory):
    audit = json.loads((directory / "audit.json").read_text(encoding="utf-8"))
    panels, count = {}, 0
    for day in DAYS:
        path = directory / f"{day}.csv"
        if _hash(path) != audit["panels"][day]["csv_sha256"]:
            raise ValueError(f"Changed blind panel for {day}")
        with path.open(encoding="utf-8", newline="") as f:
            rows = csv.reader(f)
            if next(rows) != ["case_id", "minutes"]:
                raise ValueError("Unexpected columns")
            panel = [Case(*r) for r in rows]
        if len(panel) != PER_DAY or len(panel) % SIZE:
            raise ValueError("Incomplete fleet panel")
        for case in panel:
            count += 1
            if case.case_id != f"f{count:05}":
                raise ValueError("Misplaced or overlapping vessel")
        panels[day] = panel
    return panels


def episode(cases, worker, tape, budget, allocate):
    env = Fleet(cases, worker, tape, budget)
    for i, case in enumerate(cases):
        state = env.observe()
        cap = allocate(state)
        result = env.step(cap)
        yield dict(position=i, vessel=case.case_id, before=state.left, grant=cap,
                   override=cap < state.limit, path=result.path, target=result.target,
                   alert=result.alert, tick=result.tick, queries=result.queries,
                   failures=result.failures, loss=result.cost / 1000)


def _rows(dev, panels, seeds, tapes, stamps, writer, trained):
    for task in TASKS:
        for seed in seeds:
            base, voi, plans, stamp = (trained[task, seed] if trained is not None
                                       else build(dev, task, seed))
            if stamps is not None and (stamp != stamps[task, seed]
                                       or stamp["decisions"] != _fingerprints(plans)):
                raise ValueError(f"Learned policy differs from the lock for {task}, {seed}")
            for budget in BUDGETS:
                for policy in POLICIES:
                    worker = voi if policy == "risk_voi" else base
                    allocate = allocator(policy, budget, plans)
                    for day, panel in panels.items():
                        for tape in tapes:
                            for start in range(0, len(panel), SIZE):
                                block = panel[start:start + SIZE]
                                for row in episode(block, worker, tape, budget, allocate):
                                    row.update(day=day, task=task, seed=seed, tape=tape, budget=budget,
                                               policy=policy, fleet=f"g{start // SIZE:03}")
                                    writer.writerow([int(row[k]) if type(row[k]) is bool else row[k]
                                                     for k in FIELDS])
                                    yield row
            base.clear()
            voi.clear()
            print(f"Evaluated {task} seed {seed}", flush=True)


def run(output, *, directory=DATA, smoke=False, trained=None):
    if output.exists():
        raise FileExistsError(output)
    dev = load()
    if smoke:
        # Development only, with an older date and no blind files or lock required.
        panels = {"winter": dev["winter"][:SIZE * 3]}
        dev = {k: v[:120] for k, v in dev.items()}
        stamps, seeds, tapes, draws = None, SEEDS[:1], TAPES[:1], 100
    else:
        lock = json.loads((directory / "lock.json").read_text(encoding="utf-8"))
        fits = lock.pop("fits")
        if lock != protocol():
            raise ValueError("Changed source, development data or protocol")
        stamps = {(f["task"], f["seed"]): f for f in fits}
        if len(stamps) != len(TASKS) * len(SEEDS) or len(fits) != len(stamps):
            raise ValueError("Missing or duplicate policy stamp")
        panels = read_panels(directory / "cases")
        seeds, tapes, draws = SEEDS, TAPES, DRAWS
    output.mkdir(parents=True, exist_ok=False)
    with (output / "paths.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        report(_rows(dev, panels, seeds, tapes, stamps, writer, trained), output, draws=draws)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", type=Path, help="Generate a new lock using only January")
    mode.add_argument("--output", type=Path, help="Write a new evaluation directory")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        if args.smoke:
            parser.error("Smoke runs cannot freeze policies")
        freeze(args.freeze)
    else:
        run(args.output, smoke=args.smoke)
