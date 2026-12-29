"""Recompute rates, temporal budgets and costs. --paths also audits complete event logs."""
import argparse
import csv
from itertools import product
from math import isclose
from pathlib import Path

import numpy as np

from docs.preference.verify import compare
from src.agent_rl.stream.env import target
from src.agent_rl.traffic import benchmark as b, data, env, metrics, train


def records(folder=b.ROOT):
    rows = []
    for task, profile in product(b.TASKS, env.PROFILES):
        with (folder / f"runs-{task}-{profile}.csv").open(encoding="utf-8", newline="") as f:
            for raw in csv.DictReader(f):
                row = {k: v if k in ("task", "profile", "day", "policy") else
                       float(v) if k in ("congestion", "idle", "loss") else int(v)
                       for k, v in raw.items()}
                assert row["task"] == task and row["profile"] == profile
                rows.append(row)
    return rows


def verify(folder=b.ROOT, *, smoke=False):
    days = data.VALID if smoke else data.DAYS
    seeds = train.SEEDS[:1] if smoke else train.SEEDS
    tapes = train.TAPES[:1] if smoke else train.TAPES
    assert max(data.TRAIN) < min(data.VALID) <= max(data.VALID) < min(data.DAYS)
    support = {}
    for day in days:
        ships = data.load(day)
        for task in b.TASKS:
            y = [target(s.minutes, task) for s in ships]
            support[day, task] = (len(ships), sum(y), sum(s.scored for s in ships),
                                  sum(label and s.scored for label, s in zip(y, ships, strict=True)))
    rows = records(folder)
    for r in rows:
        n, pos, k, positive = support[r["day"], r["task"]]
        assert (r["full_n"], r["full_positive"], r["n"], r["positive"]) == (n, pos, k, positive)
        assert r["quota"] == r["queries"] == n // env.PROFILES[r["profile"]]
        assert 0 <= r["denied"] <= n
        assert min(r["congestion"], r["idle"]) >= 0
        cost = (4 * r["full_miss"] + r["full_false_alarm"] + .02 * r["full_ticks"]
                + .04 * r["full_positive_ticks"] + .03 * r["queries"] + r["congestion"] + r["idle"])
        assert isclose(cost, r["loss"], rel_tol=0., abs_tol=2e-9)
    report = metrics.summarize(rows, days, b.TASKS, env.PROFILES, seeds, tapes,
                               train.POLICIES, 100 if smoke else b.DRAWS)
    compare(data._read(folder / "report.json"), report)
    total = sum(support[d, "slow"][0] for d in days)
    scored = sum(support[d, "slow"][2] for d in days)
    return total, scored, len(rows)


def check_path(day, task, profile, tape, row, trace):
    """Rebuild the ledger independently of the policy and the environment's cost helpers."""
    y = day.labels[task]
    faults = np.random.default_rng(tape).random((len(y), 6)) < .15
    paid = np.zeros(len(y), dtype=int)
    age_at_stop = np.full(len(y), -1)
    alarm = np.zeros(len(y), dtype=bool)
    charges = np.zeros(145)
    carry = set()
    failures = attempts = elective = 0
    fatigue = congestion = idle = 0.
    log = iter(trace.ledger)
    for now in range(7, 143):
        live = carry | set(np.flatnonzero(day.arrival == now))
        if not live:
            fatigue *= .85
            continue
        t, grants, bought, waiting, alerts, cap = next(log)
        assert t == now and cap == 144 - int(48 * fatigue)
        eligible = {i for i in live if paid[i] < 2}
        assert grants == len(bought) == len(set(bought)) and set(bought) <= eligible
        attempts += grants
        assert attempts == int((day.arrival <= now).sum()) // env.PROFILES[profile]
        elective += grants if len(eligible) > grants else 0
        for i in bought:
            paid[i] += 1
            failures += int(faults[i, now - day.arrival[i]])
        carry = set(waiting)
        allowed = {i for i in live if now - day.arrival[i] < 5}
        assert carry <= allowed and set(alerts) <= live - carry
        w = len(carry)
        assert w == len(waiting) <= cap
        extra = .02 * w ** 2 / 144 + .015 * fatigue * w
        unused = .003 * (min(cap, len(allowed)) - w)
        congestion += extra
        idle += unused
        charges[now] += .03 * grants + .02 * w + extra + unused
        fatigue = .85 * fatigue + .15 * w / 144
        alarm[list(alerts)] = True
        done = list(live - carry)
        assert (age_at_stop[done] < 0).all()
        age_at_stop[done] = now - day.arrival[done]
    assert not carry and next(log, None) is None and (age_at_stop >= 0).all()
    assert row["queries"] == attempts and row["active"] == elective
    assert row["failures"] == failures and row["scored_queries"] == paid[day.scored].sum()
    assert isclose(row["congestion"], congestion, abs_tol=1e-9)
    assert isclose(row["idle"], idle, abs_tol=1e-9)
    for prefix, mask in (("", day.scored), ("full_", np.ones(len(y), bool))):
        assert row[prefix + "miss"] == (mask & y & ~alarm).sum()
        assert row[prefix + "false_alarm"] == (mask & ~y & alarm).sum()
        assert row[prefix + "ticks"] == age_at_stop[mask].sum()
    assert row["full_positive_ticks"] == age_at_stop[y].sum()
    final = np.where(y, 4 * ~alarm + .04 * age_at_stop, alarm.astype(float))
    np.add.at(charges, day.arrival + 7, final)
    np.testing.assert_allclose(charges, trace.charges, atol=1e-9, rtol=1e-10)


def replay_paths(folder=b.ROOT, *, smoke=False):
    tables, actors = b.read_lock()
    runs = records(folder)
    checked = 0
    for day in (data.VALID if smoke else data.DAYS):
        panel = b.panels([day], b.ROOT)[0]
        seen = {}
        for row in runs:
            if row["day"] != day:
                continue
            task, profile, name, seed = (row[k] for k in ("task", "profile", "policy", "seed"))
            tape = [int(day.replace("-", "")), row["tape"]]
            weights = actors[task, profile, seed][name]
            key = task, profile, name, row["tape"], weights.tobytes()
            if key not in seen:
                output, trace = env.rollout(panel, task, profile, tape, tables[task],
                                            weights, greedy=name == "greedy", trace=True)
                check_path(panel, task, profile, tape, output, trace)
                seen[key] = output
                checked += 1
            compare({k: row[k] for k in seen[key]}, seen[key])
        print("Verified event logs", day, checked, flush=True)
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=b.ROOT)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--paths", action="store_true")
    args = parser.parse_args()
    b.read_lock()
    n, k, size = verify(args.results, smoke=args.smoke)
    print(f"Verified {n} fleet arrivals, {k} scored identities and {size} runs", flush=True)
    if args.paths:
        print("Distinct schedules checked", replay_paths(args.results, smoke=args.smoke))
