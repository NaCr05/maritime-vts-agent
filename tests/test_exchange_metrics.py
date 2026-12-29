"""Synthetic paired runs with independently checkable alert and resource effects."""
from collections import Counter
import csv
from itertools import product
import json

import numpy as np
import pytest

from docs.exchange import review, verify
from src.agent_rl.exchange import metrics


def _rows(profile="tight"):
    # All policies have identical loss, waits and calls. Only exchange catches
    # vessel 1 and avoids false alarms on vessels 4 and 5.
    for p, i in product(metrics.POLICIES, range(10)):
        focal = p == metrics.FOCAL and profile != "open"
        alert = i in ((1, 2, 3) if focal else (2, 3, 4, 5))
        calls = int(i == 2)
        yield dict(day="d", task="slow", profile=profile, policy=p, seed=11, tape=29,
                   zone="a" if i == 4 else "b", vessel=f"v{i}", arrival=7,
                   target=i < 4, alert=alert, tick=3, queries=calls, failures=0,
                   loss=1., peak=1, denied=0, first_query=0 if calls else -1,
                   path="Q" * calls + "WWW" + ("A" if alert else "C"))


def _focus(records):
    summary, paired = metrics.summarize(records, draws=500)
    assert len(summary) == 9 and len(paired) == 8
    return (next(r for r in summary if r["policy"] == metrics.FOCAL),
            next(r for r in paired if r["baseline"] == "risk_sl"))


def test_joint_requires_both_rate_gains_but_allows_cost_ties():
    row, pair = _focus(_rows())
    assert row["safe_runs"] == pair["fnr_wins"] == pair["fpr_wins"] == pair["joint_wins"] == 1
    assert pair["ties"] == 1
    assert pair["loss_wins"] == pair["delay_wins"] == pair["query_wins"] == 0
    for change in (dict(loss=1 - 1e-8), dict(tick=2), dict(queries=0, first_query=-1)):
        records = (dict(r, **change) if r["policy"] == "risk_sl" else r for r in _rows())
        row, pair = _focus(records)
        assert row["safe"] == 1 and pair["joint_wins"] == 0

    # Separate marginal wins on different runs must not count as joint.
    rows = []
    for seed, r in product((11, 23), list(_rows())):
        if r["policy"] == "risk_sl" and r["target"] == (seed == 11):
            r = dict(r, alert=r["vessel"] in ("v1", "v2", "v3"))
        rows.append(dict(r, seed=seed))
    _, pair = _focus(rows)
    assert pair["fnr_wins"] == pair["fpr_wins"] == 1 and pair["joint_wins"] == 0


def test_both_guards_use_joint_on_the_same_run():
    rows = []
    for seed, r in product(range(3), list(_rows())):
        if r["policy"] == "joint":
            r = dict(r, alert=seed <= int(r["vessel"][1:]) < 4, loss=(1.5, .5, 1.)[seed])
        if r["policy"] in ("deadline", "task_cvar"):
            r = dict(r, alert=r["target"], loss=.1)
        rows.append(dict(r, seed=seed))
    # The pooled comparisons tie. Seed 0 fails recall and seed 1 fails CVaR.
    row, pair = _focus(rows)
    assert row["safe"] == 1 and row["guard_runs"] == 2 and row["feasible_runs"] == 3
    assert row["safe_runs"] == pair["joint_wins"] == 1


def test_class_specific_denominators_and_open_ties():
    _, pair = _focus(_rows())
    # One false alert among one negative in zone a and among five in zone b.
    assert (pair["delta_fpr"], pair["fpr_lo"], pair["fpr_hi"]) == (.333333, .2, 1.)
    # Zone a has no positives. A draw containing only that zone is omitted.
    assert (pair["delta_fnr"], pair["fnr_lo"], pair["fnr_hi"]) == (.25, .25, .25)
    row, pair = _focus(_rows("open"))
    assert row["safe"] is row["guard"] is row["feasible"] is pair["joint_wins"] is None
    assert pair["ties"] == 1 and pair["fpr_wins"] == pair["fnr_wins"] == 0
    for target, missing in ((True, "fpr"), (False, "fnr")):
        row, pair = _focus(dict(r, target=target) for r in _rows())
        assert row[missing] is row["safe"] is pair["joint_wins"] is None
        assert all(pair[missing + suffix] is None for suffix in ("_lo", "_hi", "_wins"))


def test_complete_matched_grid_and_no_overwrite(tmp_path):
    rows = list(_rows())
    expected = metrics.report(rows, tmp_path, draws=100)
    np.random.default_rng(23).shuffle(rows)
    assert metrics.summarize(rows, draws=100) == expected
    with pytest.raises(FileExistsError):
        metrics.report(rows, tmp_path)
    legacy = [dict(r, policy="residual") if r["policy"] == "joint" else r for r in rows]
    for bad in ([], legacy, rows[1:], rows + rows[:1], [r for r in rows if r["policy"] != "linear"]):
        with pytest.raises(ValueError):
            metrics.summarize(bad, draws=50)


def test_independent_integer_audit_and_matched_alerts(tmp_path):
    assert verify.POLICIES == metrics.POLICIES and metrics.BOOTSTRAP_SEED == 20270131
    key = ("d", "slow", "tight")
    rows = []
    cube = np.zeros((9, 15, 10, 5), dtype=np.int64)
    for j, (seed, tape) in enumerate(verify.RUNS):
        for r in _rows():
            i = verify.POLICIES.index(r["policy"])
            ship = int(r["vessel"][1:])
            cube[i, j, ship] = 100, r["alert"], r["tick"], r["queries"], 0
            rows.append(dict(r, seed=seed, tape=tape))
    metrics.report(rows, tmp_path)

    def table(name, field):
        with (tmp_path / name).open(encoding="utf-8", newline="") as stream:
            return {(*key, r[field]): r for r in csv.DictReader(stream)}

    summary = table("summary.csv", "policy")
    paired = table("paired.csv", "baseline")
    zone = (np.arange(10) != 4).astype(int)
    truth = np.arange(10) < 4
    draws = np.random.default_rng(20270131).multinomial(2, [.5, .5], size=10000)
    counts = {"slow": Counter()}
    verify.check_panel(key, cube, truth, zone, draws, summary, paired, counts)
    assert counts["slow"]["runs"] == 15 and counts["slow"]["any_excess"] == 0
    alerts = verify.matched_alerts(cube, truth)
    assert set(alerts) == {"joint", "myopic"}
    assert all(c["recovered"] == 15 and c["both"] == 30 for c in alerts.values())
    paired[(*key, "joint")]["fpr_lo"] = "0"
    with pytest.raises(AssertionError):
        verify.check_panel(key, cube, truth, zone, draws, summary, paired, counts)


def test_all_seven_policies_have_hard_prefix_limits():
    assert verify.METERED == {"deadline", "joint", "fixed_order", "linear", "myopic", "imitation", "exchange"}
    starts = np.array([7, 7, 7, 8])
    verify.check_prefixes("slow", starts, ["WQC", "C", "C", "C"], 1)
    with pytest.raises(AssertionError, match="query"):
        verify.check_prefixes("slow", starts, ["QWC", "C", "C", "C"], 1)
    with pytest.raises(AssertionError, match="delay"):
        verify.check_prefixes("slow", np.array([7]), ["WWWWWC"], 1)


def test_audit_roster_and_grid_checks_use_only_synthetic_ship_days(tmp_path, monkeypatch):
    monkeypatch.setattr(verify, "DATA", tmp_path)
    assert len(verify.DAYS) == 15 and len(verify.GRID) == 90
    assert verify.DAYS == tuple(sorted(set(verify.DAYS)))
    assert verify.DAYS == review.INITIAL + review.APPENDED
    assert {"2026-07-11", "2026-08-09", "2026-09-06"} <= set(review.INITIAL)
    assert review.APPENDED == ("2026-09-27", "2026-09-28", "2026-09-30")
    day = "2000-01-01"
    path = tmp_path / f"{day}.csv"

    def write(n=100, grid="N40W124", start=7, end=11):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("case_id", "zone", "arrival", "minutes"))
            for i in range(1, n + 1):
                writer.writerow((f"c20000101{i:04}", grid, end if i == n else start, "2" * 60 + "0" * 20))
        return dict(csv_sha256=verify.digest(path), selected=n, available=n, candidates=n,
                    excluded_development=0, excluded_previous_days=0, zones={grid: n},
                    observed_minutes=80 * n)

    lines, ids, _, starts, labels, _, draws = verify.roster(day, write())
    assert len(lines) == len(ids) == 100 and (starts[0], starts[-1]) == (7, 11)
    assert len(verify.roster(day, write(n=1200))[0]) == 1200
    assert labels["slow"].all() and not labels["sparse"].any()
    assert draws.shape == (10000, 1)
    for kwargs in (dict(n=99), dict(n=1201), dict(grid="40W124"), dict(start=6), dict(end=12)):
        with pytest.raises(AssertionError):
            verify.roster(day, write(**kwargs))


def test_review_keeps_all_dates_when_appended_results_differ(tmp_path, capsys):
    # The original dates all pass. One appended day misses the lower bound
    # against joint on one panel, so the full experiment must fail.
    spec = dict(dates=verify.DAYS, tasks=("slow", "sparse"), policies=metrics.POLICIES,
                primary=("joint", "fixed_order", "linear", "myopic", "imitation"))
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps(spec), encoding="utf-8")
    summary, paired = [], []
    for day, task, profile, name in product(verify.DAYS, spec["tasks"], verify.BUCKETS, metrics.POLICIES):
        key = dict(day=day, task=task, profile=profile)
        limited = profile != "open"
        delta = .1 if limited and name != metrics.FOCAL else 0.
        summary.append(dict(**key, policy=name, cases=100, positives=40, loss=.5, cvar=1.,
                            fnr=.1 + delta, fpr=.1 + delta, delay_minutes=30, queries=.1,
                            query_cost=.003, safe=1, safe_runs=15))
        if name != metrics.FOCAL:
            fails = (day, task, profile, name) == (review.APPENDED[-1], "slow", "tight", "joint")
            paired.append(dict(**key, policy=metrics.FOCAL, baseline=name, runs=15, ties=15,
                               joint_wins=15 if limited else "", delta_fnr=delta, delta_fpr=delta,
                               delta_loss=0., delta_delay_minutes=0., delta_queries=0., loss_lo=0.,
                               delay_lo=0., query_lo=0., fnr_lo=0. if fails else delta, fpr_lo=delta))
    for file, rows in (("summary.csv", summary), ("paired.csv", paired)):
        with (tmp_path / file).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(reversed(rows))  # Report membership follows the lock, not file order.
    review.main(tmp_path)
    output = capsys.readouterr().out
    initial, other = output.split("Initial 12 dates")[1].split("Appended 3 dates")
    appended, all_days = other.split("All 15 dates")
    for group, total in ((initial, 720), (appended, 180)):
        for name in ("joint", "myopic", "risk_sl"):
            assert f"\n{name} " in group
        assert f"joint runs {total}/{total}" in group
    assert "Primary strict comparisons 240/240" in initial
    assert "Primary strict comparisons 59/60" in appended
    assert "Primary strict comparisons 299/300" in all_days
    assert "Days passing every primary comparison 14/15" in all_days
    assert "Overall stable advantage no" in all_days
    lock.write_text(json.dumps(dict(spec, dates=review.INITIAL)), encoding="utf-8")
    with pytest.raises(ValueError, match="appended dates"):
        review.main(tmp_path)
