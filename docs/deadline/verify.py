"""Recompute matched outcomes and check each zone's cumulative spend at every tick."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import groupby, product
import json
from operator import itemgetter
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from docs.cvar.verify import tail_numerator
from docs.world.verify import (BUCKETS, HEADER, LEGAL, LIMITS, METRICS, RUNS, SEEDS, TAPES,
                               check_run, compare, digest, intervals)

DOC = Path(__file__).resolve().parent
DATA = DOC / "cases"
DAYS = ("2026-05-16", "2026-05-27", "2026-06-05", "2026-06-14", "2026-06-25")
GRID = set(product(DAYS, LIMITS, BUCKETS))
POLICIES = ("risk_sl", "residual", "world_crl", "task_cvar", "flat_time",
            "unmetered", "one_stage", "myopic", "deadline")
METERED = {"deadline", "flat_time", "one_stage", "myopic"}
FOCAL = POLICIES[-1]
MISS_REF = POLICIES.index("task_cvar")
TAIL_REF = POLICIES.index("residual")


def table(path, field, names):
    rows = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert len(reader.fieldnames) == len(set(reader.fieldnames))
        for row in reader:
            key = row["day"], row["task"], row["profile"], row[field]
            assert key not in rows and None not in row and None not in row.values(), key
            rows[key] = row
    assert set(rows) == {(*g, name) for g in GRID for name in names}
    return rows


def roster(day, panel):
    source = DATA / f"{day}.csv"
    assert digest(source) == panel["csv_sha256"]
    with source.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        assert next(reader) == ["case_id", "zone", "arrival", "minutes"]
        lines = list(reader)
    n = len(lines)
    assert 300 <= n == panel["selected"] == min(1200, panel["available"])
    assert sum(panel[k] for k in ("excluded_development", "excluded_previous_days", "available")) == panel["candidates"]
    assert Counter(row[1] for row in lines) == panel["zones"]
    assert sum(80 - row[3].count(".") for row in lines) == panel["observed_minutes"]
    assert lines == sorted(lines, key=lambda r: (int(r[2]), r[0]))
    ids = {r[0]: i for i, r in enumerate(lines)}
    assert sorted(ids) == [f"c{day.replace('-', '')}{i:04}" for i in range(1, n + 1)]
    faults = {tape: [] for tape in TAPES}
    for vessel, _, arrival, minutes in lines:
        assert 7 <= int(arrival) <= 137 and str(int(arrival)) == arrival
        assert len(minutes) == 80 and set(minutes) <= set(".01234")
        assert minutes[:10].count(".") <= 6 and max(minutes[:10]) >= "2"
        for tape in TAPES:
            bits = 0
            for tick in range(6):
                key = f"stream-fault-v1/{tape}/{vessel}/{tick}".encode()
                if int(sha256(key).hexdigest()[:16], 16) * 100 < (15 << 64):
                    bits |= 1 << tick
            faults[tape].append(bits)
    truth = {"slow": np.array([r[3][60:].count("0") >= 5 for r in lines]),
             "sparse": np.array([r[3][60:].count(".") > 15 for r in lines])}
    zones, zone = np.unique([r[1] for r in lines], return_inverse=True)
    starts = zone * 145 + np.array([int(r[2]) for r in lines])
    nz = len(zones)
    draws = np.random.default_rng(20270119).multinomial(nz, [1 / nz] * nz, size=10000)
    return lines, ids, zone, starts, truth, faults, draws


def check_prefixes(task, starts, paths, nz):
    """Fund only from ships that already arrived in the same UTC zone.

    Each path contains exactly one W per elapsed tick. A leading or
    interleaved Q never advances the clock and failed attempts still count.
    """
    width = 145
    length = nz * width

    def counts(indices):
        return np.bincount(indices, minlength=length).reshape(nz, width)

    arrivals = counts(starts)
    seen = arrivals.cumsum(axis=1)
    stops = np.empty_like(starts)
    calls = []
    for i, path in enumerate(paths):
        tick, _, _, slots, *_ = LEGAL[path]
        stops[i] = starts[i] + tick
        for t in slots:
            calls.append(starts[i] + t)
    # Active after the decision means W was authorized at this tick.
    waits = (arrivals - counts(stops)).cumsum(axis=1)
    spent = counts(calls).cumsum(axis=1)
    minutes = 10 * waits.cumsum(axis=1)
    for label, violated in (("query", spent > (8 * seen) // 25),
                            ("delay", minutes > int(LIMITS[task][1]) * seen)):
        assert not violated.any(), (label, "prefix cap exceeded at zone/tick", np.argwhere(violated)[:4])


def check_panel(key, cube, truth, zone, draws, summary, paired, violations):
    _, task, profile = key
    n, pos, nr = len(truth), int(truth.sum()), len(RUNS)
    neg = n - pos
    cents, alert, ticks, queries, failures = np.moveaxis(cube, -1, 0)
    miss = 1 - alert[:, :, truth]
    fn = miss.sum(axis=2)
    fp = alert[:, :, ~truth].sum(axis=2)
    cost = cents.sum(axis=2)
    tail = tail_numerator(cents)
    delay = 10 * ticks.sum(axis=2)
    calls = queries.sum(axis=2)
    limited = profile != "open"
    fcap, dcap, qcap = LIMITS[task] if limited else (None, None, None)
    if limited and neg:
        feasible = (fp / neg <= fcap) & (delay / n <= dcap) & (calls / n <= qcap)
        pooled = ((fp.sum(axis=1) / (neg * nr) <= fcap)
                  & (delay.sum(axis=1) / (n * nr) <= dcap)
                  & (calls.sum(axis=1) / (n * nr) <= qcap))
    if limited and pos:
        guard = fn <= fn[MISS_REF]
        pooled_guard = fn.sum(axis=1) <= fn[MISS_REF].sum()
    assess = limited and pos > 0 and neg > 0
    if assess:
        safe = feasible & guard & (tail <= tail[TAIL_REF])
        pooled_safe = pooled & pooled_guard & (tail.sum(axis=1) <= tail[TAIL_REF].sum())
        violations[task].update(
            runs=nr, any_excess=int((~safe[-1]).sum()),
            fpr=int((fp[-1] / neg > fcap).sum()),
            delay=int((delay[-1] / n > dcap).sum()),
            queries=int((calls[-1] / n > qcap).sum()),
            fnr=int((fn[-1] > fn[MISS_REF]).sum()),
            cvar=int((tail[-1] > tail[TAIL_REF]).sum()))

    loss_ci = intervals(cents - cents[-1], zone, draws, 100)
    delay_ci = intervals(10 * (ticks - ticks[-1]), zone, draws, 1)
    query_ci = intervals(queries - queries[-1], zone, draws, 1)
    if pos:
        fn_ci = intervals(miss - miss[-1], zone[truth], draws, 1)
    for i, policy in enumerate(POLICIES):
        expected = dict(
            zones=draws.shape[1], cases=n, positives=pos, seeds=len(SEEDS), tapes=len(TAPES),
            loss=cost[i].sum() / (100 * n * nr), cvar=tail[i].sum() / (100 * n * nr),
            fnr=fn[i].sum() / (pos * nr) if pos else None,
            fpr=fp[i].sum() / (neg * nr) if neg else None,
            delay_minutes=delay[i].sum() / (n * nr), queries=calls[i].sum() / (n * nr),
            failures=failures[i].sum() / (n * nr), query_cost=3 * calls[i].sum() / (100 * n * nr),
            fpr_cap=fcap, delay_cap=dcap, query_cap=qcap,
            feasible=int(pooled[i]) if limited and neg else None,
            feasible_runs=int(feasible[i].sum()) if limited and neg else None,
            guard=int(pooled_guard[i]) if limited and pos else None,
            guard_runs=int(guard[i].sum()) if limited and pos else None,
            safe=int(pooled_safe[i]) if assess else None,
            safe_runs=int(safe[i].sum()) if assess else None)
        compare(summary[(*key, policy)], expected)
        if policy == FOCAL:
            continue
        win, fewer, earlier = cost[i] > cost[-1], fn[i] > fn[-1], delay[i] > delay[-1]
        cheaper = calls[i] > calls[-1]
        preserve = (cost[i] >= cost[-1]) & (fn[i] >= fn[-1])
        expected = dict(
            runs=nr, delta_loss=(cost[i] - cost[-1]).sum() / (100 * n * nr),
            delta_cvar=(tail[i] - tail[-1]).sum() / (100 * n * nr),
            loss_lo=loss_ci[0, i], loss_hi=loss_ci[1, i],
            loss_wins=int(win.sum()), ties=int((cost[i] == cost[-1]).sum()),
            delta_fnr=(fn[i] - fn[-1]).sum() / (pos * nr) if pos else None,
            fnr_lo=fn_ci[0, i] if pos else None, fnr_hi=fn_ci[1, i] if pos else None,
            fnr_wins=int(fewer.sum()) if pos else None,
            delta_fpr=(fp[i] - fp[-1]).sum() / (neg * nr) if neg else None,
            delta_queries=(calls[i] - calls[-1]).sum() / (n * nr),
            delta_delay_minutes=(delay[i] - delay[-1]).sum() / (n * nr),
            delay_lo=delay_ci[0, i], delay_hi=delay_ci[1, i], delay_wins=int(earlier.sum()),
            query_lo=query_ci[0, i], query_hi=query_ci[1, i], query_wins=int(cheaper.sum()),
            joint_wins=int((preserve & earlier & cheaper & safe[-1]).sum()) if assess else None)
        row = paired[(*key, policy)]
        assert row["policy"] == FOCAL
        compare(row, expected)


def matched_alerts(cube, truth):
    """Exploratory timing check on the same positive windows, including recall by 40 min."""
    alerts = cube[..., 1][:, :, truth].astype(bool)
    ticks = cube[..., 2][:, :, truth]
    result = {}
    for name in ("task_cvar", "myopic"):
        i = POLICIES.index(name)
        both = alerts[i] & alerts[-1]
        delta = ticks[i][both] - ticks[-1][both]
        result[name] = Counter(
            positives=both.size, both=int(both.sum()),
            earlier=int((delta > 0).sum()), later=int((delta < 0).sum()),
            saved_minutes=int(10 * delta.sum()),
            control_by_40=int((alerts[i] & (ticks[i] <= 4)).sum()),
            full_by_40=int((alerts[-1] & (ticks[-1] <= 4)).sum()),
            recovered=int((~alerts[i] & alerts[-1]).sum()),
            lost=int((alerts[i] & ~alerts[-1]).sum()))
    return result


def main(out):
    summary = table(out / "summary.csv", "policy", POLICIES)
    paired = table(out / "paired.csv", "baseline", POLICIES[:-1])
    blind = json.loads((DATA / "blind.json").read_text(encoding="utf-8"))
    assert digest(DATA / "dev.json") == blind["dev_sha256"]
    lock = json.loads((DOC / "lock.json").read_text(encoding="utf-8"))
    assert lock["dev_sha256"] == blind["dev_sha256"]
    changes = {name: Counter() for name in ("myopic", "one_stage", "flat_time", "unmetered")}
    assert set(blind["panels"]) == set(DAYS)
    rosters = {d: roster(d, blind["panels"][d]) for d in DAYS}
    nships = sum(len(r[1]) for r in rosters.values())
    assert len(set().union(*(r[1] for r in rosters.values()))) == nships == blind["distinct_panel_ids"]
    totals = Counter()
    timing = {}
    violations = {task: Counter() for task in LIMITS}
    seen = set()
    with (out / "paths.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        assert next(reader) == HEADER
        for key, panel in groupby(reader, itemgetter(0, 1, 2)):
            assert key in GRID and key not in seen, key
            day, task, profile = key
            lines, ids, zone, starts, labels, faults, draws = rosters[day]
            n = len(ids)
            truth = labels[task].tolist()
            cube = np.empty((len(POLICIES), len(RUNS), n, len(METRICS)), dtype=np.int64)
            groups = set()
            reference = {}
            limited = {}
            for group, rows in groupby(panel, itemgetter(3, 4, 5)):
                name, seed, tape = group
                p, r = POLICIES.index(name), RUNS.index((int(seed), int(tape)))
                assert (p, r) not in groups, group
                groups.add((p, r))
                try:
                    matrix, paths = check_run(rows, profile, lines, ids, starts, truth,
                                              faults[int(tape)], draws.shape[1])
                    if name in METERED and profile != "open":
                        check_prefixes(task, starts, paths, draws.shape[1])
                        totals["prefix_runs"] += 1
                except Exception as exc:
                    raise RuntimeError((key, group, reader.line_num)) from exc
                cube[p, r] = matrix
                if profile == "open":
                    assert reference.setdefault(r, paths) == paths, ("open mismatch", key, group)
                    if name != "risk_sl":
                        totals["matches"] += n
                    if name == FOCAL:
                        totals["focal"] += n
                elif name == FOCAL or name in changes:
                    limited[name, r] = paths
            assert len(groups) == len(POLICIES) * len(RUNS), key
            if limited:
                for name, count in matched_alerts(cube, labels[task]).items():
                    timing.setdefault((task, name), Counter()).update(count)
                for r in range(len(RUNS)):
                    for name, count in changes.items():
                        different = cube[POLICIES.index(name), r] != cube[-1, r]
                        count.update(pairs=n, paths=sum(a != b for a, b in
                                     zip(limited[name, r], limited[FOCAL, r])),
                                     alerts=int(different[:, 1].sum()), ticks=int(different[:, 2].sum()),
                                     queries=int(different[:, 3].sum()))
            check_panel(key, cube, labels[task], zone, draws, summary, paired, violations)
            seen.add(key)
            totals.update(paths=n * len(groups),
                          actions=int(cube[..., 2].sum() + cube[..., 3].sum() + cube[..., 2].size),
                          queries=int(cube[..., 3].sum()), failures=int(cube[..., 4].sum()))
            print(f"Audited {len(seen)}/{len(GRID)} {day} {task} {profile}, {n} vessels", flush=True)
    assert seen == GRID
    for (task, name), count in timing.items():
        print("Positive alerts", task, name, dict(count))
    assert totals["prefix_runs"] == len(DAYS) * len(LIMITS) * (len(BUCKETS) - 1) * len(RUNS) * len(METERED)
    print(f"Verified per-zone prefix limits for delay and queries across {totals['prefix_runs']} runs.")
    for name, count in changes.items():
        print(name, "vs full on limited runs", dict(count))
    for task, counts in violations.items():
        print(FOCAL, task, "limited runs and overlapping excess counts", dict(counts))
    assert totals["paths"] == nships * len(LIMITS) * len(BUCKETS) * len(RUNS) * len(POLICIES)
    assert totals["matches"] == (len(POLICIES) - 1) * totals["focal"]
    assert totals["focal"] == nships * len(LIMITS) * len(RUNS)
    print(f"Verified {nships} vessels, {totals['paths']} paths, {totals['actions']} actions, "
          f"{totals['queries']} queries, {totals['failures']} failed calls.")
    print(f"Verified {totals['matches']} open policy matches, including {totals['focal']} deadline matches.")
    print(f"Verified {len(summary)} policy summaries, {len(paired)} paired contrasts, "
          "five constraints, joint wins and zone bootstrap intervals for loss, FNR, delay and queries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Output of a full benchmark run")
    main(parser.parse_args().directory)
