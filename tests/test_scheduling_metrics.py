"""Exercise support, endpoint direction, and the small-sample gate."""
import numpy as np
import pytest

from src.agent_rl.scheduling import metrics as m


def row():
    return dict(n=100, positive=10, full_n=180, full_positive=40,
                queries=15, quota=15, ticks=10, full_ticks=30, miss=2, false_alarm=40,
                full_miss=11, full_false_alarm=70, roc_tp=9., roc_fp=45., roc_bg_tp=27., roc_bg_fp=25.)


def arrays():
    return np.tile(m.fraction(row()), (7, 3, 1, 1))


def test_background_rates_are_not_differences_of_rates():
    u, d = m.fraction(row())
    s = m.fields(u / d)
    assert s["bg_fnr"] == .1 and s["bg_fpr"] == .5
    assert s["fixed_bg_fnr"] == .3 and s["fixed_bg_fpr"] == .6
    assert s["bg_delay_seconds"] == 150 and s["delay_seconds"] == 60


@pytest.mark.parametrize("key,value", [("roc_tp", 9.3), ("queries", 10), ("positive", 0),
                                       ("full_miss", 55), ("roc_bg_fp", np.nan)])
def test_illegal_row(key, value):
    with pytest.raises(ValueError):
        m.fraction({**row(), key: value})


def test_equal_policy_does_not_count_as_improvement():
    v = arrays()
    result = m.paired(v, v)
    assert result["stable_background"] and result["joint_groups"] == 0
    assert not result["stable"] and not m.paired(v, v, gate=True)["accept"]


@pytest.mark.parametrize("key", m.LIMITS)
def test_robust_dominance_with_veto(key):
    base = arrays()
    better = base.copy()
    better[:, :, 0, :2] -= 1
    assert m.paired(better, base, gate=True)["accept"]
    assert m.paired(better, base)["stable"]
    better[:, :, 0, m.FIELDS.index(key)] += 2
    assert not m.paired(better, base, gate=True)["accept"]
    assert not m.paired(better, base)["stable"]


def test_cross_seed_failure_and_support_mismatch():
    base = arrays()
    v = base.copy()
    v[:, 0, 0, :2] -= 3
    v[:, 1, 0, :2] += 1
    result = m.paired(v, base)
    assert result["day_wins"]["joint"] == 7 and result["trial_wins"]["joint"] == 1
    assert not result["stable"]
    v[:, 1, 0, -1] += 1
    with pytest.raises(ValueError):
        m.paired(v, base)
