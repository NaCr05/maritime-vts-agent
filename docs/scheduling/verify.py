"""Check release arithmetic and optionally reconstruct each service and risk decision."""
import argparse
from itertools import product
from math import ceil, isclose
from pathlib import Path

import numpy as np

from docs.preference.verify import compare
from docs.traffic.verify import check_path
from src.agent_rl.scheduling import benchmark as b, data, env, metrics, train as t
from src.agent_rl.stream.env import target


def roc_counts(scores, y, mask):
    # Independent sort. The last included positive identifies the tie group.
    pos = np.sort(scores[mask & y])[::-1]
    boundary = pos[ceil(len(pos) * env.TARGET) - 1]
    tie = (len(pos) * env.TARGET - np.sum(pos > boundary)) / np.sum(pos == boundary)

    def count(group):
        x = scores[group]
        return float(np.sum(x > boundary) + tie * np.sum(x == boundary))

    return dict(roc_threshold=boundary, roc_tie=tie, roc_tp=count(mask & y),
                roc_fp=count(mask & ~y), roc_bg_tp=count(~mask & y), roc_bg_fp=count(~mask & ~y))


class Ledger:
    """Recover the final public and paid inputs from service traces, not actor state."""

    def __init__(self):
        self.tables = b.old.read_lock()[1]
        self.count = 0

    def __call__(self, panel, task, profile, tape, cutoff, row, path):
        day = panel.day
        check_path(day, task, profile, tape, row, path)
        n = len(day.arrival)
        faults = np.random.default_rng(tape).random((n, 6)) < .15
        delivered = np.zeros((n, 6), bool)
        alerts = np.zeros(n, bool)
        stopped = np.full(n, -1)
        live = set()
        for now, _, bought, keep, alarm, _ in path.ledger:
            live.update(day.batches[now].tolist())
            i = np.asarray(bought, int)
            age = now - day.arrival[i]
            delivered[i, age] = ~faults[i, age]
            alerts[list(alarm)] = True
            survivors = set(keep)
            stopped[list(live - survivors)] = now
            live = survivors
        stop = stopped - day.arrival
        np.testing.assert_array_equal(stop, path.stop)
        i = np.arange(n)
        evidence = np.where(delivered[i, stop], day.detail[i, stop],
                            np.where((stop > 0) & delivered[i, stop-1],
                                     env.DETAILS + day.detail[i, stop-1], 0))
        free = day.observed[i, stop]
        table = self.tables[task]
        base = table[free, 0].clip(1e-8, 1-1e-8)
        paid = table[free + evidence, 0].clip(1e-8, 1-1e-8)
        p = .75 * panel.forecasts[i, stop, int(task == "sparse")] + .25 * base
        ratio = paid / (1-paid) * (1-base) / base
        risk = (p * ratio) / (1-p+p * ratio)
        np.testing.assert_allclose(risk, path.risk, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(alerts, risk >= cutoff)
        for field, value in roc_counts(risk, day.labels[task], day.scored).items():
            assert isclose(row[field], value, abs_tol=1e-9), field
        self.count += 1


def records(folder):
    rows = []
    for task, profile in product(t.TASKS, t.PROFILES):
        batch = b.read_rows(folder / f"runs-{task}-{profile}.csv")
        assert all((r["task"], r["profile"]) == (task, profile) for r in batch)
        rows.extend(batch)
    return rows


def calibration(shared, tables, params):
    panels = b.old.prepare(b.old.data.VALID, shared, b.old.ROOT)
    for task, profile in product(t.TASKS, t.PROFILES):
        ref = params[task, profile, t.SEEDS[0]]["supervised"]
        expected = t.calibrate(panels, task, profile, tables[task], ref)
        for seed in t.SEEDS:
            saved = data._read(b.ROOT / "weights" / f"{task}-{profile}-{seed}.json")
            compare(saved["calibration"], expected)


def verify(folder=b.ROOT, *, paths=False, smoke=False):
    shared, tables, params, cutoffs, choices = b.read_lock()
    assert max(b.old.data.TRAIN) < min(b.old.data.VALID)
    assert max(b.old.data.VALID) < min(data.GATE) <= max(data.GATE) < min(data.DAYS)
    assert set(data.DAYS).isdisjoint(b.old.data.HISTORY + b.old.data.DAYS)
    calibration(shared, tables, params)
    days, seeds, tapes = data.DAYS, t.SEEDS, t.TAPES
    if smoke:
        days, seeds, tapes = data.GATE[:2], seeds[:1], tapes[:1]
    ledger = Ledger() if paths else None
    runs = records(folder)
    validation = b.read_rows(b.ROOT / "validation.csv")
    n = scored = 0
    for gate, batch, dates in ((True, validation, data.GATE), (False, runs, days)):
        index = {(r["task"], r["profile"], r["day"], r["seed"], r["tape"], r["policy"]): r
                 for r in batch}
        assert len(index) == len(batch)
        for day in dates:
            ships = data.load(day)
            total, new = len(ships), sum(r.scored for r in ships)
            if not gate:
                n += total
                scored += new
            for task in t.TASKS:
                positives = [r for r in ships if target(r.minutes, task)]
                small = sum(r.scored for r in positives)
                for r in batch:
                    if day != r["day"] or task != r["task"]:
                        continue
                    assert (r["n"], r["positive"], r["full_n"], r["full_positive"]) == (
                        new, small, total, len(positives))
                    assert r["quota"] == r["queries"] == total // t.PROFILES[r["profile"]]
                    assert 0 <= r["roc_tie"] <= 1 and 0 <= r["roc_threshold"] <= 1
                    assert 0 <= r["scored_queries"] <= r["queries"] and 0 <= r["failures"] <= r["queries"]
                    cost = (4*r["full_miss"] + r["full_false_alarm"] + .02*r["full_ticks"]
                            + .04*r["full_positive_ticks"] + .03*r["queries"] + r["congestion"] + r["idle"])
                    assert isclose(cost, r["loss"], abs_tol=2e-9, rel_tol=0)
                    if r["policy"] == "safe":
                        p, s = r["profile"], r["seed"]
                        used = "robust" if choices[task, p, s] else "supervised"
                        ref = index[task, p, day, s, r["tape"], used]
                        assert r == dict(ref, policy="safe")
            if paths:
                current = b.prepare(day, shared)
                for r in b.evaluate(current, day, tables, params, cutoffs, t.SEEDS if gate else seeds,
                                    b.GATE_TAPES if gate else tapes, gate=gate, audit=ledger):
                    key = r["task"], r["profile"], day, r["seed"], r["tape"], r["policy"]
                    compare(index[key], r)
                print("Audited", day, ledger.count, flush=True)
    compare(data._read(folder / "report.json"),
            metrics.summarize(runs, days, seeds, tapes, choices, 100 if smoke else metrics.DRAWS))
    return n, scored, len(runs) // len(t.POLICIES), len(runs), ledger.count if ledger else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=b.ROOT)
    parser.add_argument("--paths", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    n, k, groups, rows, checks = verify(args.results, paths=args.paths, smoke=args.smoke)
    print(f"Verified {n} arrivals, {k} new identities, {groups} pairs, {rows} runs, {checks} replays")
