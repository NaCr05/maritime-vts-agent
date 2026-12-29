"""Rebuild labels, timing parity, calibrated risk decisions and statistical reports offline."""
from collections import defaultdict
import csv
from itertools import product
from math import isclose

from docs.preference.verify import compare
from src.agent_rl.asymmetric import benchmark as b, data, forward, metrics, replay, train
from src.agent_rl.preference import desk
from src.agent_rl.stream.env import target


def verify_fit():
    b.read_lock()
    sizes = {d: len(data.load(d)) for d in data.VALID}
    parent = data._read(b.previous.ROOT / "lock.json")["fits"]
    for spec in parent:
        task, seed = spec["task"], spec["seed"]
        entries = data._read(b._path(b.ROOT, task, seed))
        for profile, entry in entries.items():
            old = spec["profiles"][profile]
            info = entry["calibration"]
            for field in ("base_slates", "gated_slates", "candidates", "waits"):
                assert info[field] == old[field] > 0
            gates = info["gates"]
            for candidate in gates:
                for r, d in zip(candidate["days"], data.VALID, strict=True):
                    assert r["n"] == sizes[d]
                    assert r["voluntary"] + r["mandatory"] == r["queries"] == r["quota"]
                    assert r["voluntary"] <= replay.target(r["quota"])
                    metrics._validate(r)
            first = gates[0]["days"]
            best = gates[info["choice"]]["days"]
            assert all(a["miss"] <= ref["miss"] for a, ref in zip(best, first, strict=True))
            assert all(sum(a[k] for a in best) <= sum(a[k] for a in first)
                       for k in ("false_alarm", "ticks"))
            assert sum(round(a["loss"] * 1000) for a in best) <= sum(
                round(a["loss"] * 1000) for a in first)


def panels():
    assert max(data.DAYS) < min(data.TRAIN) <= max(data.TRAIN) < min(data.VALID)
    assert max(data.VALID) < min(forward.DAYS)
    assert set(data.DAYS).isdisjoint(forward.DAYS)
    assert (set(data.DAYS) | set(forward.DAYS)).isdisjoint(data.archived())
    return {study: {d: (data.load(d) if study == "retrospective" else forward.load(d)) for d in days}
            for study, days in b.STUDIES.items()}


def _row(row):
    slots = row.pop("voluntary_slots")
    r = {k: x if k in ("task", "day", "profile", "policy") else
         float(x) if k == "loss" else int(x) for k, x in row.items()}
    active = tuple(map(int, slots.split("."))) if slots else ()
    assert tuple(sorted(set(active))) == active
    assert len(active) == r["queries"] - r["mandatory"]
    fee = (4000 * r["miss"] + 1000 * r["false_alarm"] + 30 * r["queries"]
           + 20 * r["ticks"] + 40 * r["positive_ticks"])
    assert isclose(fee / 1000, r["loss"], abs_tol=1e-9)
    assert r["ticks"] * 10 <= r["n"] * desk.LIMITS[r["task"]][1]
    if r["policy"] in ("greedy", "pairwise", "listwise"):
        assert r["exits"] == 0
    return r, active


def check_study(study, groups, report, folder=b.ROOT):
    assert set(report) == set(replay.TRACKS)
    events, signatures = defaultdict(dict), {}
    expected = set(product(b.TASKS, desk.PROFILES, groups, b.SEEDS, b.TAPES))
    count = 0
    for mode in replay.TRACKS:
        rows = []
        for task, p in product(b.TASKS, desk.PROFILES):
            period = desk.PROFILES[p][1]
            arrivals = {d: sorted({w.arrival for w in values}) for d, values in groups.items()}
            pos = {d: sum(target(w.minutes, task) for w in values) for d, values in groups.items()}
            with (folder / f"{study}-{mode}-{task}-{p}.csv").open(encoding="utf-8", newline="") as f:
                for record in csv.DictReader(f):
                    r, active = _row(record)
                    d, name = r["day"], r["policy"]
                    key = task, p, d, r["seed"], r["tape"]
                    assert key in expected and (r["task"], r["profile"]) == (task, p)
                    assert (r["positive"], r["n"]) == (pos[d], len(groups[d]))
                    assert r["queries"] == r["quota"] == len(arrivals[d][::period])
                    for i, tick in enumerate(active, 1):
                        assert arrivals[d][0] <= tick <= desk.LAST
                        issued = sum(t <= tick for t in arrivals[d][::period])
                        assert i <= (issued if mode == "free" else replay.target(issued))
                    assert (mode, name) not in events[key]
                    events[key][mode, name] = active
                    if mode == "paced":
                        signatures[key, name] = r
                    elif mode == "matched" and events[key]["paced", name] == active:
                        assert r == signatures[key, name]
                    rows.append(r)
        rebuilt = metrics.summarize(rows, tuple(groups), b.TASKS, desk.PROFILES, b.SEEDS,
                                    b.TAPES, train.POLICIES, b.DRAWS, matched=mode == "matched")
        compare(report[mode], rebuilt)
        count += len(rows)
    assert events.keys() == expected
    for slots in events.values():
        cap = min(len(slots["paced", name]) for name in train.POLICIES)
        assert all(slots["matched", name] == slots["paced", name][:cap] for name in train.POLICIES)
    return len(expected), count


def verify_runs(records, folder=b.ROOT):
    studies = data._read(folder / "report.json")["studies"]
    assert studies.keys() == records.keys()
    totals = [check_study(s, groups, studies[s], folder) for s, groups in records.items()]
    return tuple(map(sum, zip(*totals, strict=True)))


if __name__ == "__main__":
    verify_fit()
    cases = panels()
    groups, count = verify_runs(cases)
    n = sum(len(g) for study in cases.values() for g in study.values())
    print(f"Verified {n} ships, {groups} matched groups, {count} records")
