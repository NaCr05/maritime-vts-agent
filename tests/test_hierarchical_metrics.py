"""Averaging repeated fits and failure schedules must preserve paired vessels."""
from itertools import product

import pytest

from src.agent_rl.hierarchical.metrics import report, summarize


def _rows():
    for tape, seed, policy, vessel in product((17, 29), (0, 1), ("hrl", "fixed"), "abc"):
        if policy == "hrl":
            success = {"a": True, "b": seed == 1, "c": tape == 17}
            credits = 8 + seed
        else:
            success = {"a": False, "b": True, "c": tape == 29}
            credits = 7
        yield dict(split="test", budget=10, failure=0.2, tape=tape, vessel=vessel,
                   policy=policy, seed=seed, certified=success[vessel], credits=credits, calls=6)


def test_paired_vessel_counts_and_rewards():
    summary, paired, seeds = summarize(_rows(), draws=500)
    assert len(summary) == 6 and len(paired) == 3 and len(seeds) == 12
    hrl = next(r for r in summary if r["tape"] == "pooled" and r["policy"] == "hrl")
    assert (hrl["cases"], hrl["tapes"], hrl["seeds"]) == (3, 2, 2)
    assert (hrl["certified"], hrl["coverage"], hrl["calls"]) == (2, 0.666667, 6)
    assert (hrl["credits"], hrl["reward"]) == (8.5, 0.496667)
    assert [r["certified"] for r in seeds if r["policy"] == "hrl" and r["tape"] == 17] == [2, 3]
    assert [r["delta_coverage"] for r in paired] == [0.5, -0.166667, 0.166667]
    p = paired[-1]
    assert (p["wins"], p["losses"], p["ties"]) == (1, 1, 1)
    assert p["delta_reward"] == 0.136667
    assert p["coverage_lo"] < p["delta_coverage"] < p["coverage_hi"]
    assert p["reward_lo"] < p["delta_reward"] < p["reward_hi"]


def test_pooled_interval_averages_within_vessel_before_resampling():
    # Each vessel reverses its winner on tape 29, with equal costs across policies.
    rows = [dict(r, credits=7, certified=(r["policy"] == "hrl") == (r["tape"] == 17)) for r in _rows()]
    other = [dict(r, split="other", vessel="d") for r in rows if r["tape"] == 17 and r["vessel"] == "a"]
    summary, paired, seeds = summarize(rows + other, draws=100, pooled_only=True)
    assert {r["tape"] for r in summary + paired} == {"pooled"}
    assert {r["tape"] for r in seeds} == {"pooled", 17, 29}
    a, b = paired
    assert a["cases"] == a["wins"] == a["tapes"] == 1
    assert a["coverage_lo"] == a["coverage_hi"] == 1
    assert b["cases"] == b["ties"] == 3
    assert b["coverage_lo"] == b["coverage_hi"] == b["reward_lo"] == b["reward_hi"] == 0


def test_reports_do_not_depend_on_input_order_or_replace_a_run(tmp_path):
    a, b = tmp_path / "one", tmp_path / "two"
    report(_rows(), a, draws=100)
    report(reversed(list(_rows())), b, draws=100)
    for name in ("summary.csv", "paired.csv", "seeds.csv"):
        result = (a / name).read_bytes()
        assert result == (b / name).read_bytes()
        assert result.startswith(b"split,budget,") and b"\r" not in result
    with pytest.raises(FileExistsError):
        report(_rows(), a, draws=100)


def test_reject_missing_or_duplicate_policy_seed_pairs():
    rows = list(_rows())
    for invalid in ([], rows[:-1], rows + rows[:1], [r for r in rows if r["policy"] != "hrl"],
                    [r for r in rows if (r["tape"], r["vessel"]) != (17, "c")],
                    [dict(rows[0], credits=11)] + rows[1:]):
        with pytest.raises(ValueError):
            summarize(invalid, draws=100)
