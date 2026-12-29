"""Audit the complete trajectory log without importing the planner or simulator."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import combinations, groupby, product
import json
import math
from operator import itemgetter
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("This audit requires assertions (do not use -O)")
DOC = Path("docs/world")
DATA = DOC / "cases"
DAYS = ("2026-02-08", "2026-03-24", "2026-04-07", "2026-05-09", "2026-06-11")
SEEDS = (11, 23, 37, 47, 61)
TAPES = (29, 53, 83)
RUNS = tuple(product(SEEDS, TAPES))
POLICIES = ("risk_sl", "priority_sl", "risk_voi", "residual", "world", "exogenous", "myopic", "world_crl")
FOCAL = POLICIES[-1]
LIMITS = {"slow": (0.25, 42., 0.32), "sparse": (0.16, 45., 0.32)}
BUCKETS = {"tight": (1, 6), "medium": (2, 3), "open": None}
GRID = set(product(DAYS, LIMITS, BUCKETS))
METRICS = ("cents", "alert", "tick", "queries", "failures")
HEADER = ("day task profile policy seed tape zone vessel arrival target alert tick queries "
          "failures loss peak denied first_query path").split()


def digest(file):
    return sha256(file.read_text(encoding="utf-8").encode()).hexdigest()


def read_table(file, strategy):
    index = {}
    with file.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = row["day"], row["task"], row["profile"], row[strategy]
            assert key not in index and None not in row, key
            index[key] = row
    wanted = POLICIES if strategy == "policy" else POLICIES[:-1]
    assert set(index) == {(*g, p) for g in GRID for p in wanted}
    return index


def compare(row, expected):
    keys = set(row) - {"day", "task", "profile", "policy", "baseline"}
    assert keys == set(expected), (keys ^ set(expected), row)
    for k, v in expected.items():
        if v is None:
            assert row[k] == "", (k, v, row)
        else:
            val = float(row[k])
            tolerance = 0 if isinstance(v, (int, np.integer)) or k.endswith("_cap") else 5.00001e-7
            assert math.isfinite(val) and abs(val - v) <= tolerance, (k, v, row)


def day_info(day, audit):
    info = audit["panels"][day]
    source = DATA / f"{day}.csv"
    assert digest(source) == info["csv_sha256"]
    with source.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        assert next(reader) == ["case_id", "zone", "arrival", "minutes"]
        lines = list(reader)
    n = len(lines)
    assert 300 <= n == info["selected"] == min(1200, info["available"])
    assert info["candidates"] == info["excluded_development"] + info["excluded_previous_days"] + info["available"]
    assert Counter(row[1] for row in lines) == info["zones"]
    assert sum(80 - r[3].count(".") for r in lines) == info["observed_minutes"]
    assert lines == sorted(lines, key=lambda row: (int(row[2]), row[0]))
    zones = sorted(set(r[1] for r in lines))
    nz = len(zones)
    by_zone = {z: i for i, z in enumerate(zones)}
    by_id = {}
    # Precompute the six tick faults for each vessel on each common random tape.
    failures = [[] for _ in TAPES]
    for i, (v, z, t, minutes) in enumerate(lines):
        assert v not in by_id and 7 <= int(t) <= 137 and str(int(t)) == t
        assert len(minutes) == 80 and not set(minutes).difference(".01234")
        assert minutes[:10].count(".") <= 6 and max(minutes[:10]) >= "2"
        by_id[v] = i
        for flags, tape in zip(failures, TAPES):
            bits = 0
            for tick in range(6):
                word = sha256(f"stream-fault-v1/{tape}/{v}/{tick}".encode()).hexdigest()[:16]
                if int(word, 16) * 100 < (15 << 64):
                    bits |= 1 << tick
            flags.append(bits)
    assert sorted(by_id) == [f"c{day.replace('-', '')}{i:04}" for i in range(1, n + 1)]
    zone = np.array([by_zone[r[1]] for r in lines])
    arrival = np.array([int(r[2]) for r in lines])
    y = {"slow": np.array([r[3][60:].count("0") >= 5 for r in lines]),
         "sparse": np.array([r[3][60:].count(".") > 15 for r in lines])}
    weights = np.random.default_rng(20261231).multinomial(nz, [1 / nz] * nz, size=10000)
    return lines, by_id, zone, arrival, y, failures, weights


def legal_paths():
    # Every tick has at most one Q, followed by W or the unique terminal action.
    table = {}
    for tick, calls, alert in product(range(6), range(3), range(2)):
        for slots in combinations(range(tick + 1), calls):
            path = "".join(("Q" if t in slots else "") + ("W" if t < tick else "CA"[alert])
                           for t in range(tick + 1))
            table[path] = (tick, calls, alert, slots, sum(1 << t for t in slots),
                           str(slots[0] if slots else -1), str(tick), str(calls), str(alert))
    return table


LEGAL = legal_paths()


def check_usage(profile, zones, starts, ends, calls, peak):
    # Discrete intervals include the terminal decision tick, but no pending settlement.
    length = zones * 145
    active = (np.bincount(starts, minlength=length) -
              np.bincount(ends + 1, minlength=length)).cumsum()
    assert np.all(active[144::145] == 0) and active.min() >= 0
    seen = active[starts]
    for delta in range(1, 6):
        seen = np.maximum(seen, active[np.minimum(starts + delta, ends)])
    assert np.array_equal(seen, peak), ("peak", np.flatnonzero(seen != peak)[:8])
    if profile == "open" or not calls:
        return
    cap, period = BUCKETS[profile]
    # Group all usage between two successive UTC refills. For every contiguous
    # k-period interval, total consumption may not exceed cap + k - 1.
    slots = 144 // period
    key = np.asarray(calls)
    buckets = key // 145 * slots + key % 145 // period
    spend = np.bincount(buckets, minlength=zones * slots).reshape(zones, slots)
    net = np.empty((zones, slots + 1), dtype=np.int64)
    net[:, 0] = 0
    net[:, 1:] = np.cumsum(spend - 1, axis=1)
    excess = net[:, 1:] - np.minimum.accumulate(net[:, :-1], axis=1) - (cap - 1)
    assert excess.max() <= 0, ("bucket exceeded", profile, np.argwhere(excess > 0)[:5])


def check_run(rows, profile, manifest, ids, starts, truths, fault_bits, nz):
    n = len(ids)
    results = [None] * n
    paths = [None] * n
    peak = [0] * n
    calls = []
    for row in rows:
        (_, _, _, _, _, _, zone, v, at, y, reported_alert, reported_tick, reported_calls,
         failed, loss, reported_peak, denied, first, path) = row
        i = ids[v]
        assert paths[i] is None and manifest[i][1] == zone and manifest[i][2] == at, row
        assert truths[i] == int(y) and y in ("0", "1"), row
        tick, q, alert, slots, mask, first_s, tick_s, q_s, alert_s = LEGAL[path]
        assert reported_tick == tick_s and reported_calls == q_s and first == first_s, row
        assert reported_alert == alert_s and 0 <= int(denied) <= tick + 1 - q, row
        if profile == "open":
            assert denied == "0", row
        failures = (fault_bits[i] & mask).bit_count()
        assert int(failed) == failures, row
        cents = 2 * tick + 3 * q
        if truths[i]:
            cents += 4 * tick + 400 * (1 - alert)
        else:
            cents += 100 * alert
        assert abs(cents - 100 * float(loss)) < 1e-8, row
        for t in slots:
            calls.append(starts[i] + t)
        paths[i] = path
        results[i] = cents, alert, tick, q, failures
        peak[i] = int(reported_peak)
    assert None not in paths, "Missing vessel"
    matrix = np.asarray(results, dtype=np.int64)
    check_usage(profile, nz, starts, starts + matrix[:, 2], calls, peak)
    return matrix, paths

def intervals(deltas, zones, weights, scale):
    # Aggregate integer differences by zone first. Each bootstrap sample is
    # divided by its own count of included ships and the matched-run count.
    counts = np.bincount(zones, minlength=weights.shape[1])
    denominators = weights @ counts
    keep = denominators > 0
    sums = np.zeros((len(counts), len(deltas)), dtype=np.int64)
    np.add.at(sums, zones, deltas.sum(axis=1).T)
    samples = (weights[keep] @ sums) / (denominators[keep, None] * len(RUNS) * scale)
    return np.percentile(samples, [2.5, 97.5], axis=0)


def check_stats(key, cube, truth, zone, weights, summary, paired, violations):
    day, task, profile = key
    n, pos, nr, nz = len(truth), int(truth.sum()), len(RUNS), weights.shape[1]
    neg = n - pos
    loss, alert, ticks, queries, failed = (cube[..., i] for i in range(len(METRICS)))
    miss = 1 - alert[:, :, truth]
    false = alert[:, :, ~truth].sum(axis=2)
    delay = ticks.sum(axis=2) * 10
    visits = queries.sum(axis=2)
    cost = loss.sum(axis=2)
    misses = miss.sum(axis=2)
    bounded = profile != "open" and neg > 0
    fcap, dcap, qcap = LIMITS[task] if profile != "open" else (None, None, None)
    if bounded:
        def within(fp, d, q, m):
            return ((fp / (neg * m) <= fcap) & (d / (n * m) <= dcap) &
                    (q / (n * m) <= qcap))
        feasible = within(false, delay, visits, 1)
        violations[task].update(
            runs=nr, any_excess=int((~feasible[-1]).sum()),
            fpr=int((false[-1] / neg > fcap).sum()),
            delay=int((delay[-1] / n > dcap).sum()),
            queries=int((visits[-1] / n > qcap).sum()))
        overall = within(false.sum(axis=1), delay.sum(axis=1), visits.sum(axis=1), nr)
    loss_ci = intervals(loss - loss[-1], zone, weights, 100)
    if pos:
        fn_ci = intervals(miss - miss[-1], zone[truth], weights, 1)
    for i, p in enumerate(POLICIES):
        expected = dict(zones=nz, cases=n, positives=pos, seeds=len(SEEDS), tapes=len(TAPES),
                        loss=cost[i].sum() / (100 * n * nr),
                        fnr=misses[i].sum() / (pos * nr) if pos else None,
                        fpr=false[i].sum() / (neg * nr) if neg else None,
                        queries=visits[i].sum() / (n * nr), failures=failed[i].sum() / (n * nr),
                        delay_minutes=delay[i].sum() / (n * nr),
                        query_cost=3 * visits[i].sum() / (100 * n * nr),
                        fpr_cap=fcap, delay_cap=dcap, query_cap=qcap,
                        feasible=int(overall[i]) if bounded else None,
                        feasible_runs=int(feasible[i].sum()) if bounded else None)
        compare(summary[(*key, p)], expected)
        if p == FOCAL:
            continue
        win = cost[i] > cost[-1]
        fewer = misses[i] > misses[-1]
        expected = dict(runs=nr, delta_loss=(cost[i] - cost[-1]).sum() / (100 * n * nr),
                        loss_lo=loss_ci[0, i], loss_hi=loss_ci[1, i],
                        loss_wins=int(win.sum()), ties=int((cost[i] == cost[-1]).sum()),
                        delta_fnr=(misses[i] - misses[-1]).sum() / (pos * nr) if pos else None,
                        fnr_lo=fn_ci[0, i] if pos else None, fnr_hi=fn_ci[1, i] if pos else None,
                        fnr_wins=int(fewer.sum()) if pos else None,
                        delta_fpr=(false[i] - false[-1]).sum() / (neg * nr) if neg else None,
                        delta_queries=(visits[i] - visits[-1]).sum() / (n * nr),
                        delta_delay_minutes=(delay[i] - delay[-1]).sum() / (n * nr),
                        joint_wins=int((win & fewer & feasible[-1]).sum()) if pos and bounded else None)
        row = paired[(*key, p)]
        assert row["policy"] == FOCAL
        compare(row, expected)


def main(out):
    summary = read_table(out / "summary.csv", "policy")
    paired = read_table(out / "paired.csv", "baseline")
    blind = json.loads((DATA / "blind.json").read_text(encoding="utf-8"))
    assert digest(DATA / "dev.json") == blind["dev_sha256"]
    assert json.loads((DOC / "lock.json").read_text(encoding="utf-8"))["dev_sha256"] == blind["dev_sha256"]
    assert set(blind["panels"]) == set(DAYS)
    rosters = {d: day_info(d, blind) for d in DAYS}
    ships = set().union(*(set(r[1]) for r in rosters.values()))
    assert len(ships) == sum(len(r[1]) for r in rosters.values()) == blind["distinct_panel_ids"]
    total = actions = attempts = failures = matched = focal_matched = 0
    seen = set()
    violations = {task: Counter() for task in LIMITS}
    with (out / "paths.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        assert next(reader) == HEADER
        for key, panel in groupby(reader, itemgetter(0, 1, 2)):
            assert key in GRID and key not in seen, key
            day, task, profile = key
            manifest, ids, zone, arrival, labels, bits, weights = rosters[day]
            n = len(ids)
            truth = labels[task].tolist()
            starts = zone * 145 + arrival
            all_runs = set()
            cube = np.empty((len(POLICIES), len(RUNS), n, len(METRICS)), dtype=np.int64)
            ref = {}
            for group, rows in groupby(panel, itemgetter(3, 4, 5)):
                policy, seed, tape = group
                p, r = POLICIES.index(policy), RUNS.index((int(seed), int(tape)))
                assert (p, r) not in all_runs, group
                all_runs.add((p, r))
                try:
                    matrix, paths = check_run(rows, profile, manifest, ids, starts, truth,
                                              bits[TAPES.index(int(tape))], weights.shape[1])
                except Exception as exc:
                    raise RuntimeError((key, group, reader.line_num)) from exc
                cube[p, r] = matrix
                if profile == "open" and policy != "risk_voi":
                    assert ref.setdefault(r, paths) == paths, ("open mismatch", key, group)
                    if policy != "risk_sl":
                        matched += n
                    if policy == FOCAL:
                        focal_matched += n
            assert len(all_runs) == len(POLICIES) * len(RUNS), key
            check_stats(key, cube, labels[task], zone, weights, summary, paired, violations)
            seen.add(key)
            total += n * len(all_runs)
            actions += int(cube[..., 2].sum() + cube[..., 3].sum() + cube[..., 2].size)
            attempts += int(cube[..., 3].sum())
            failures += int(cube[..., 4].sum())
            print(f"Audited {len(seen)}/{len(GRID)} {day} {task} {profile}: {n} ships, "
                  f"{n * len(all_runs)} paths", flush=True)
    assert seen == GRID
    for task, counts in violations.items():
        print(FOCAL, task, "limited runs and overlapping excess counts", dict(counts))
    assert total == len(ships) * 2 * 3 * 15 * 8
    assert matched == 6 * focal_matched and focal_matched == len(ships) * 2 * 15
    print(f"Verified {len(ships)} vessels, {total} paths, {actions} actions, "
          f"{attempts} queries, {failures} failed calls.", flush=True)
    print(f"Verified {matched} open policy matches, including {focal_matched} world_crl matches.", flush=True)
    print(f"Verified {len(summary)} policy summaries, {len(paired)} paired contrasts, "
          "feasibility, joint wins and zone bootstrap intervals for loss and FNR.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Output of a full benchmark run")
    main(parser.parse_args().directory)
