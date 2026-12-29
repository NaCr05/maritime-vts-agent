"""Synthetic tests of constrained comparisons under paired geographic resampling."""
from itertools import product

import numpy as np
import pytest

from src.agent_rl.world import metrics


@pytest.fixture(autouse=True)
def limits(monkeypatch):
    monkeypatch.setitem(metrics.LIMITS, "slow", (0.25, 42.0, 0.32))


def _rows(profile="tight"):
    for policy, seed, tape, i in product(sorted(metrics.POLICIES), (11, 23), (29, 53), range(8)):
        focal = policy == "world_crl"
        # A contains one positive. B has three positives and four negatives.
        # First average out the paired seed effect, then resample A and B.
        diff = (1 if i == 0 else -1) + (1 if seed == 11 else -1)
        alert = i in ((0, 1, 2, 4) if focal else (3, 4, 5))
        calls = int(i < (3 if tape == 29 else 1)) if focal else 2
        path = ("WWWW", "WWWWQ", "WWWQWQ")[calls] + ("A" if alert else "C")
        yield dict(day="d1", task="slow", profile=profile, policy=policy, seed=seed, tape=tape,
                   zone="A" if i == 0 else "B", vessel=f"v{i}", arrival=7 + i,
                   target=i < 4, alert=alert, tick=4, queries=calls, failures=0,
                   loss=2 if focal else 2 + diff, peak=1, denied=0,
                   first_query=(-1, 4, 3)[calls], path=path)


def _focus(rows):
    summary, paired = metrics.summarize(rows, draws=500)
    assert len(summary) == 8 and len(paired) == 7
    return (next(r for r in summary if r["policy"] == "world_crl"),
            next(p for p in paired if p["baseline"] == "risk_sl"))


def test_intervals_weight_ships_for_loss_and_positives_for_miss_rate():
    focal, pair = _focus(_rows())
    assert (focal["zones"], focal["cases"], focal["positives"]) == (2, 8, 4)
    assert (pair["delta_loss"], pair["loss_lo"], pair["loss_hi"]) == (-0.75, -1, 1)
    assert (pair["delta_fnr"], pair["fnr_lo"], pair["fnr_hi"]) == (0.5, 0.333333, 1)
    assert (pair["delta_fpr"], pair["delta_queries"], pair["delta_delay_minutes"]) == (0.25, 1.75, 0)
    assert (focal["fnr"], focal["fpr"], focal["delay_minutes"]) == (0.25, 0.25, 40)
    assert (focal["queries"], focal["query_cost"]) == (0.25, 0.0075)
    # Focal is feasible on average but only one of two tapes meets the query cap.
    assert (focal["feasible"], focal["feasible_runs"]) == (1, 2)
    assert (pair["runs"], pair["loss_wins"], pair["ties"], pair["fnr_wins"], pair["joint_wins"]) == (4, 2, 0, 4, 1)


@pytest.mark.parametrize("caps", [(0.24999999, 42, 0.32), (0.25, 39.99999999, 0.32), (0.25, 42, 0.24999999)])
def test_compare_limits_before_rounding(monkeypatch, caps):
    monkeypatch.setitem(metrics.LIMITS, "slow", caps)
    focal, _ = _focus(_rows())
    assert focal["feasible"] == 0


def test_empty_class_draws_and_uncapped_policy():
    # Resampling B twice leaves no positives. Such draws must not become zero misses.
    _, pair = _focus(dict(r, target=r["zone"] == "A") for r in _rows())
    assert (pair["fnr_lo"], pair["fnr_hi"]) == (1, 1)
    _, pair = _focus(dict(r, target=False) for r in _rows())
    assert all(pair[k] is None for k in ("delta_fnr", "fnr_lo", "fnr_hi", "fnr_wins", "joint_wins"))
    focal, pair = _focus(dict(r, target=True) for r in _rows())
    assert focal["fpr"] is focal["feasible"] is focal["feasible_runs"] is None
    assert pair["delta_fpr"] is pair["joint_wins"] is None
    focal, pair = _focus(_rows("open"))
    assert all(focal[k] is None for k in ("fpr_cap", "delay_cap", "query_cap", "feasible", "feasible_runs"))
    assert pair["joint_wins"] is None


def test_contiguous_panels_are_order_invariant_and_do_not_overwrite(tmp_path):
    tight = list(_rows())
    loose = list(_rows("open"))
    first = metrics.report(iter(tight + loose), tmp_path / "a", draws=100)
    np.random.default_rng(42).shuffle(tight)
    assert metrics.report(iter(loose + tight), tmp_path / "b", draws=100) == first
    for file in ("summary.csv", "paired.csv"):
        assert (tmp_path / "a" / file).read_bytes() == (tmp_path / "b" / file).read_bytes()
    (tmp_path / "a/summary.csv").unlink()
    with pytest.raises(FileExistsError):
        metrics.report(tight, tmp_path / "a")
    assert not (tmp_path / "a/summary.csv").exists()


def test_unpaired_or_conflicting_inputs():
    rows = list(_rows())
    other = list(_rows("medium"))
    for bad in ([], rows[:-1], rows + rows[:1], rows + other + rows,
                [r for r in rows if r["policy"] != "exogenous"],
                [r for r in rows if r["policy"] != "world_crl"],
                rows + [r for r in other if r["seed"] == 11],
                rows + [dict(r, target=not r["target"]) for r in other],
                rows + [dict(r, arrival=r["arrival"] + 1) for r in other],
                rows + [dict(r, day="d2") for r in other]):
        with pytest.raises(ValueError):
            metrics.summarize(bad, draws=10)
