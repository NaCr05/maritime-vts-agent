"""Synthetic checks of matched tail losses, protection and paired zone draws."""
from itertools import product

import numpy as np
import pytest

from src.agent_rl.cvar import metrics


def test_cvar_fractional_boundary_and_run_axis():
    # Include all of the largest loss, half of the second largest and no more.
    losses = [[4, 2, 2] + [0] * 12, [1] * 15]
    np.testing.assert_allclose(metrics.cvar90(losses), [10 / 3, 1])
    assert metrics.cvar90([0, 2, 1]) == 2
    assert metrics.cvar90(range(20)) == 18.5
    for bad in ([], [-1], [np.nan], [np.inf]):
        with pytest.raises(ValueError):
            metrics.cvar90(bad)


def _rows(profile="tight"):
    # Deliberately isolate each constraint with controlled labels and costs.
    for policy, seed, i in product(metrics.POLICIES, range(4), range(15)):
        focal = policy == metrics.FOCAL
        ref = policy == metrics.REFERENCE
        misses = (0, 2, 0, 1)[seed] if focal else (1 if ref else 3)
        calls = int(focal and seed == 3 and i < 5)
        tick = 3 if focal else 4
        alert = misses <= i < 4
        loss = (3 if seed == 2 else 1.5) * int(i == 0) if focal else (1.25 if ref else 4)
        yield dict(day="d", task="slow", profile=profile, policy=policy, seed=seed, tape=29,
                   zone="a" if i == 0 else "b", vessel=f"v{i}", arrival=10 + i,
                   target=i < 4, alert=alert, tick=tick, queries=calls, failures=0,
                   loss=loss, peak=1, denied=0, first_query=0 if calls else -1,
                   path="Q" * calls + "W" * tick + ("A" if alert else "C"))


def _focus(rows):
    summary, pairs = metrics.summarize(rows, draws=500)
    assert len(summary) == 9 and len(pairs) == 8
    return (next(r for r in summary if r["policy"] == metrics.FOCAL),
            next(r for r in pairs if r["baseline"] == "risk_sl"))


def test_only_simultaneous_run_wins_count_and_cvar_is_not_pooled():
    row, pair = _focus(_rows())
    # Each run has tail 1, 1, 2, 1. Pooling all ships first would give 0.75.
    assert row["cvar"] == 1.25 and pair["delta_cvar"] == 2.75
    assert row["feasible"] == row["guard"] == row["safe"] == 1
    # Seed 1 fails the miss guard, seed 2 fails CVaR, seed 3 fails the query cap.
    assert (row["feasible_runs"], row["guard_runs"], row["safe_runs"]) == (3, 3, 1)
    assert (pair["loss_wins"], pair["fnr_wins"], pair["delay_wins"], pair["joint_wins"]) == (4, 4, 4, 1)
    assert (pair["delta_fnr"], pair["delta_delay_minutes"]) == (0.5625, 10)
    tied = (dict(r, tick=3) if r["policy"] == "risk_sl" else r for r in _rows())
    _, pair = _focus(tied)
    assert pair["delay_wins"] == pair["joint_wins"] == 0


def test_cluster_intervals_preserve_unequal_zone_sizes_and_match_runs():
    def varied():
        for row in _rows():
            if row["policy"] == "risk_sl":
                row["tick"] = (1 + row["seed"]) if row["zone"] == "a" else 5
            yield row

    _, pair = _focus(varied())
    # Zone a has one ship with mean delta -5. Zone b has 14 with delta +20.
    assert (pair["delta_delay_minutes"], pair["delay_lo"], pair["delay_hi"]) == (18.333333, -5, 20)
    assert (pair["delta_loss"], pair["loss_lo"], pair["loss_hi"]) == (3.875, 2.125, 4)
    # Among four positives, a misses on two of four focal runs and b on one.
    assert (pair["fnr_lo"], pair["fnr_hi"]) == (0.5, 0.583333)
    _, pair = _focus(dict(r, target=r["zone"] == "a") for r in _rows())
    assert pair["fnr_lo"] == pair["fnr_hi"] == 0.5


def test_unrounded_tail_guard_and_open_or_missing_classes():
    rows = (dict(r, loss=1.25 - 1e-8) if r["policy"] == "residual" else r for r in _rows())
    row, _ = _focus(rows)
    assert row["guard"] == row["feasible"] == 1 and row["safe"] == 0
    row, pair = _focus(_rows("open"))
    assert row["cvar"] == 1.25 and pair["joint_wins"] is None
    for key in ("guard", "safe", "feasible"):
        assert row[key] is row[key + "_runs"] is None
    assert row["fpr_cap"] is row["delay_cap"] is row["query_cap"] is None
    for target in (True, False):
        row, pair = _focus(dict(r, target=target) for r in _rows())
        assert row["safe"] is row["safe_runs"] is pair["joint_wins"] is None
        assert row["feasible" if target else "guard"] is None
        assert pair["delta_fpr" if target else "delta_fnr"] is None


def test_replay_order_invariance_nonoverwrite_and_unpaired_inputs(tmp_path):
    rows = list(_rows())
    expected = metrics.report(rows, tmp_path, draws=100)
    np.random.default_rng(4).shuffle(rows)
    assert metrics.summarize(iter(rows), draws=100) == expected
    with pytest.raises(FileExistsError):
        metrics.report(rows, tmp_path)
    for bad in ([], rows[:-1], rows + rows[:1], [r for r in rows if r["policy"] != "no_guard"],
                rows + [dict(r, day="other") for r in rows]):
        with pytest.raises(ValueError):
            metrics.summarize(bad, draws=10)
