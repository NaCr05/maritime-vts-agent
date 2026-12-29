"""Post-hoc two-arm sensitivity check, matching voluntary counts without pacing."""
import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path

from docs.asymmetric import verify
from src.agent_rl.asymmetric import benchmark as b, data, metrics, replay, train
from src.agent_rl.preference import desk

ARMS = ("soft_risk", "listwise_risk")
DEST = b.ROOT / "paired"


def _capped(policy, limit):
    used = 0

    def act(slate):
        nonlocal used
        if slate.required:
            return policy(slate)
        if used >= limit:
            return desk.DEFER
        action = policy(slate)
        used += action != desk.DEFER
        return action

    return act


def _read(folder, study, mode):
    pairs = defaultdict(dict)
    for task, profile in product(b.TASKS, desk.PROFILES):
        path = folder / f"{study}-{mode}-{task}-{profile}.csv"
        with path.open(encoding="utf-8", newline="") as f:
            for record in csv.DictReader(f):
                if record["policy"] not in ARMS and mode == "free":
                    continue
                row, slots = verify._row(record)
                assert (row["task"], row["profile"]) == (task, profile)
                key = row["day"], task, profile, row["seed"], row["tape"]
                name = row["policy"]
                assert name in ARMS and name not in pairs[key]
                pairs[key][name] = row, slots
    assert all(set(p) == set(ARMS) for p in pairs.values())
    return pairs


def _summary(rows, groups):
    return metrics.summarize(rows, tuple(groups), b.TASKS, desk.PROFILES, b.SEEDS,
                             b.TAPES, ARMS, b.DRAWS, matched=True)


def _limit(pair):
    return min(len(slots) for _, slots in pair.values())


def run(output, *, source=b.ROOT, rules=None):
    rules = b.schedulers(b.ROOT) if rules is None else rules
    output.mkdir(parents=True)
    reports = {}
    for study, groups in verify.panels().items():
        free = _read(source, study, "free")
        rows = []
        for key in product(groups, b.TASKS, desk.PROFILES, b.SEEDS, b.TAPES):
            day, task, p, seed, tape = key
            base, policies = rules[task, seed, p]
            limit = _limit(free[key])
            for name in ARMS:
                r, slots = free[key][name]
                if len(slots) > limit:
                    policy, gate = policies[name]
                    ships, ledger, active = replay.replay(
                        groups[day], p, task, tape, base, _capped(policy, limit), gate, paced=False)
                    if active != slots[:limit]:
                        raise ValueError("Changed free prefix")
                    r = dict(day=day, task=task, profile=p, seed=seed, tape=tape, policy=name,
                             **train.fleet.totals(ships), **ledger, **replay.diagnostics(ships))
                    slots = active
                rows.append(dict(r, voluntary_slots=".".join(map(str, slots))))
        reports[study] = _summary(rows, groups)
        b._export(output, study, "pair", rows)
        print("Matched two unpaced arms", study, flush=True)
    b.previous._write(output / "report.json", dict(studies=reports))
    check(output, source)


def check(output=DEST, source=b.ROOT):
    reports = data._read(output / "report.json")["studies"]
    assert set(reports) == set(b.STUDIES)
    total = 0
    for study, groups in verify.panels().items():
        free = _read(source, study, "free")
        pairs = _read(output, study, "pair")
        assert pairs.keys() == free.keys() == set(product(groups, b.TASKS, desk.PROFILES,
                                                           b.SEEDS, b.TAPES))
        rows = []
        for key, pair in pairs.items():
            limit = _limit(free[key])
            for name, (row, active) in pair.items():
                ref, slots = free[key][name]
                assert active == slots[:limit]
                assert all(row[k] == ref[k] for k in ("n", "positive", "quota", "queries"))
                if len(slots) == limit:
                    assert row == ref
                rows.append(row)
        verify.compare(reports[study], _summary(rows, groups))
        total += len(pairs)
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source", type=Path, default=b.ROOT)
    args = parser.parse_args()
    if args.output:
        run(args.output, source=args.source)
    else:
        print("Verified pairs", check(source=args.source))
