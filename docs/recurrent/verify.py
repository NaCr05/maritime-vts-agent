"""Audit fitted multipliers, hidden groups, service accounts, fallback and pairing."""
import argparse
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path

from docs.preference.verify import compare
from docs.traffic.verify import check_path, records
from src.agent_rl.recurrent import benchmark as b, data, env, metrics, train
from src.agent_rl.stream.env import target


def guard_map():
    choices = {}
    for t, p, s in product(b.TASKS, env.PROFILES, b.SEEDS):
        entry = data._read(b.ROOT / "weights" / f"{t}-{p}-{s}.json")["rec_dual"]
        ready = entry["history"][entry["choice"]]["feasible"]
        assert ready == any(item["feasible"] for item in entry["history"])
        choices[t, p, s] = "rec_dual" if ready else "rec_soft"
    return choices


def verify(folder=b.ROOT, *, smoke=False, paths=False):
    shared, tables, actors = b.read_lock()
    assert max(data.TRAIN) < min(data.VALID) and max(data.HISTORY) < min(data.DAYS)
    use = guard_map()
    days = data.VALID if smoke else data.DAYS
    seeds = b.SEEDS[:1] if smoke else b.SEEDS
    tapes = b.TAPES[:1] if smoke else b.TAPES
    rows = records(folder)
    pairs = defaultdict(dict)
    for r in rows:
        key = r["task"], r["profile"], r["seed"], r["tape"], r["day"]
        assert r["policy"] not in pairs[key]
        pairs[key][r["policy"]] = {k: v for k, v in r.items() if k != "policy"}
        assert 0 <= r["denied"] <= r["full_n"] and min(r["idle"], r["congestion"]) >= 0
        cost = (4 * r["full_miss"] + r["full_false_alarm"] + .02 * r["full_ticks"]
                + .04 * r["full_positive_ticks"] + .03 * r["queries"] + r["congestion"] + r["idle"])
        assert isclose(cost, r["loss"], rel_tol=0., abs_tol=2e-9)
    n = scored = checked = 0

    def audit(*args):
        nonlocal checked
        check_path(*args)
        checked += 1

    for day in days:
        ships = data.load(day)
        mask = sum(r.scored for r in ships)
        n += len(ships)
        scored += mask
        for task in b.TASKS:
            pos = [s for s in ships if target(s.minutes, task)]
            small = sum(s.scored for s in pos)
            for p, seed, tape in product(env.PROFILES, seeds, tapes):
                g = pairs[task, p, seed, tape, day]
                assert set(g) == set(train.POLICIES)
                assert g["guard"] == g[use[task, p, seed]]
                for row in g.values():
                    assert (row["n"], row["positive"]) == (mask, small)
                    assert (row["full_n"], row["full_positive"]) == (len(ships), len(pos))
                    assert row["quota"] == row["queries"] == len(ships) // env.PROFILES[p]
        if paths:
            panel = b.prepare([day], shared, b.ROOT)[0]
            for row in b.evaluate(panel, day, tables, actors, seeds, tapes, audit):
                key = row["task"], row["profile"], row["seed"], row["tape"], day
                compare(pairs[key][row.pop("policy")], row)
            print("Checked", day, checked, flush=True)
    report = metrics.summarize(rows, days, b.TASKS, env.PROFILES, seeds, tapes, train.POLICIES,
                               100 if smoke else b.DRAWS)
    compare(data._read(folder / "report.json"), report)
    return n, scored, len(pairs), len(rows), checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=b.ROOT)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--paths", action="store_true")
    args = parser.parse_args()
    n, scored, groups, runs, checks = verify(args.results, smoke=args.smoke, paths=args.paths)
    print(f"Verified {n} arrivals, {scored} new identities, {groups} groups, {runs} runs, {checks} path replays")
