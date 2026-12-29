"""Synthetic checks of safe joint improvements and causal resource limits."""
from itertools import product

import numpy as np
import pytest

from docs.deadline import verify
from src.agent_rl.deadline import metrics


def _rows(profile="tight"):
    # Separate equal-risk, earlier and cheaper decisions from the vetoes.
    for p, i in product(metrics.POLICIES, range(10)):
        focal = p == metrics.FOCAL
        calls = int(not focal and i < 4)
        tick = 3 if focal else 4
        yield dict(day="d", task="slow", profile=profile, policy=p, seed=11, tape=29,
                   zone="a" if i == 0 else "b", vessel=f"v{i}", arrival=7,
                   target=i < 4, alert=0 < i < 4, tick=tick, queries=calls, failures=0,
                   loss=1., peak=1, denied=0, first_query=0 if calls else -1,
                   path="Q" * calls + "W" * tick + ("A" if 0 < i < 4 else "C"))


def _focus(records, baseline="risk_sl"):
    summary, paired = metrics.summarize(records, draws=500)
    assert len(summary) == 9 and len(paired) == 8
    return (next(r for r in summary if r["policy"] == metrics.FOCAL),
            next(r for r in paired if r["baseline"] == baseline))


def test_joint_wins_allow_tied_risk_but_require_strictly_earlier_and_cheaper():
    row, pair = _focus(_rows())
    assert row["safe_runs"] == pair["joint_wins"] == 1
    assert pair["loss_wins"] == pair["fnr_wins"] == 0
    assert pair["ties"] == pair["delay_wins"] == pair["query_wins"] == 1
    changes = (dict(loss=1 - 1e-8), dict(alert=True), dict(tick=3), dict(queries=0, first_query=-1))
    for change in changes:
        records = (dict(r, **change) if r["policy"] == "risk_sl" else r for r in _rows())
        row, pair = _focus(records)
        assert row["safe"] == 1 and pair["joint_wins"] == 0


def test_distinct_reference_policies_and_matched_constraints():
    # A better residual miss rate and a better task_cvar tail are immaterial.
    base = [dict(r, alert=True) if r["policy"] == "residual"
            else dict(r, loss=.5) if r["policy"] == "task_cvar" else r for r in _rows()]
    row, _ = _focus(base)
    assert row["guard"] == row["safe"] == 1
    # The focal loss and FNR stay fixed. One run loses the miss guard,
    # another loses the tail constraint. Their average still qualifies.
    records = []
    for seed, r in product(range(3), base):
        if r["policy"] == "task_cvar":
            r = dict(r, alert=seed <= int(r["vessel"][1:]) < 4)
        if r["policy"] == "residual":
            r = dict(r, loss=(1.5, .5, 1.)[seed])
        records.append(dict(r, seed=seed))
    row, pair = _focus(records)
    assert row["feasible_runs"] == 3 and row["guard_runs"] == 2
    assert row["safe"] == 1 and row["safe_runs"] == pair["joint_wins"] == 1


def test_query_intervals_weight_unequal_zones_and_handle_open_or_empty_classes():
    # One ship in zone a has delta 1. Three of nine in zone b have delta 1.
    _, pair = _focus(_rows())
    assert (pair["delta_queries"], pair["query_lo"], pair["query_hi"]) == (.4, .333333, 1.)
    assert (pair["delay_lo"], pair["delay_hi"]) == (10, 10)
    row, pair = _focus(_rows("open"))
    assert row["cvar"] == 1 and pair["joint_wins"] is None
    assert all(row[k] is None for k in ("guard", "safe", "feasible", "query_cap"))
    for target in (True, False):
        row, pair = _focus(dict(r, target=target) for r in _rows())
        assert row["safe"] is pair["joint_wins"] is None
        assert pair["query_wins"] == 1


def test_incomplete_or_duplicate_runs_and_nonoverwrite(tmp_path):
    rows = list(_rows())
    expected = metrics.report(rows, tmp_path, draws=100)
    np.random.default_rng(23).shuffle(rows)
    assert metrics.summarize(rows, draws=100) == expected
    with pytest.raises(FileExistsError):
        metrics.report(rows, tmp_path)
    for bad in ([], rows[1:], rows + rows[:1], [r for r in rows if r["policy"] != "flat_time"]):
        with pytest.raises(ValueError):
            metrics.summarize(bad, draws=50)


def test_audit_uses_grant_tick_and_never_borrows_future_or_other_zone_arrivals():
    # The fourth ship arrives at tick 8, enabling exactly one paid attempt.
    starts = np.array([7, 7, 7, 8])
    verify.check_prefixes("slow", starts, ["WQC", "C", "C", "C"], 1)
    with pytest.raises(AssertionError, match="query"):
        verify.check_prefixes("slow", starts, ["QWC", "C", "C", "C"], 1)
    with pytest.raises(AssertionError, match="query"):
        verify.check_prefixes("slow", starts + [0, 0, 0, 145], ["WQC", "C", "C", "C"], 2)


def test_audit_charges_wait_on_authorization_and_counts_same_tick_arrivals():
    # The fifth W would exceed the first ship's allowance at tick 11.
    paths = ["WWWWWC", "C"]
    verify.check_prefixes("slow", np.array([7, 11]), paths, 1)
    with pytest.raises(AssertionError, match="delay"):
        verify.check_prefixes("slow", np.array([7, 12]), paths, 1)
    paths = ["WWWWWC", "WWWWC"]
    verify.check_prefixes("sparse", np.array([7, 7]), paths, 1)
    with pytest.raises(AssertionError, match="delay"):
        verify.check_prefixes("slow", np.array([7, 7]), paths, 1)
