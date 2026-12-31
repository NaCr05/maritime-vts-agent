"""Conformal cutoffs, delayed feedback and query valuation on synthetic streams."""
import numpy as np
import pytest

from src.agent_rl.event import risk
from src.agent_rl.utility.flow import Value as FixedValue


def pairs(n, positive=.30, negative=.01):
    return np.repeat([positive, negative], n), np.repeat([True, False], n)


def test_crc_finite_sample_and_exact_grid_ties():
    scores, labels = pairs(19, .0735)
    scores[0] = .012
    first = risk.initial(scores, labels)
    assert first["threshold"] == .0735 and first["misses"] == 1
    assert first["corrected_fnr"] == .10 and first["feasible"]
    # With only 18 positives, allowing one miss would exceed the adjusted risk.
    second = risk.initial(np.delete(scores, 2), np.delete(labels, 2))
    assert second["threshold"] == .012 and second["misses"] == 0
    assert not risk.initial(*pairs(8))["feasible"]
    assert not risk.initial(*pairs(100, negative=.31))["feasible"]


def test_histogram_matches_exhaustive_grid_search():
    rng = np.random.default_rng(4119)
    for n in (9, 64, 110, 2048):
        scores, labels = pairs(n)
        scores[:] = rng.random(len(scores)).round(5)
        scores[-1] = 1.
        actual = risk.initial(scores, labels)
        misses = (scores[labels, None] < risk.GRID).sum(0)
        fp = (scores[~labels, None] >= risk.GRID).sum(0)
        indices = np.flatnonzero((misses+1)/(n+1) <= .10)
        i = indices[-1] if len(indices) else 0
        assert actual["threshold"] == risk.GRID[i]
        assert actual["misses"] == misses[i] and actual["false_alarms"] == fp[i]
        assert actual["feasible"] == bool(len(indices) and (fp[i]+1)/(n+1) <= .80)


def test_only_finalized_scores_and_mature_labels_are_read():
    initial = risk.initial(*pairs(100))
    ctrl = risk.Controller(initial)
    scores, labels = pairs(64, .06)
    batches = [np.empty(0, int) for _ in range(144)]
    batches[7] = np.arange(len(scores))
    batches[8] = np.arange(len(scores), 2*len(scores))

    class Guarded:
        def __getitem__(self, ids):
            np.testing.assert_array_equal(ids, batches[7])
            return labels[ids]

    for tick in range(7, 14):
        assert ctrl.advance(tick, batches, None, None) == .30
    assert ctrl.advance(14, batches, np.r_[scores, np.nan], Guarded()) == .06
    assert ctrl.active and ctrl.positives == ctrl.negatives == 64
    with pytest.raises(ValueError, match="unsettled"):
        ctrl.advance(15, batches, np.r_[scores, np.full_like(scores, np.nan)], np.tile(labels, 2))


def test_rolling_window_expires_on_empty_ticks_and_resets_each_day():
    scores, labels = pairs(64, .15)
    batches = [np.empty(0, int) for _ in range(144)]
    batches[7] = np.arange(128)
    init = risk.initial(*pairs(80))
    ctrl = risk.Controller(init)
    for tick in range(7, 14+risk.WINDOW):
        ctrl.advance(tick, batches, scores, labels)
    assert ctrl.cut == .15 and ctrl.active
    assert ctrl.advance(14+risk.WINDOW, batches, scores, labels) == .30
    assert not ctrl.active and ctrl.positives == ctrl.negatives == 0
    assert risk.Controller(init).advance(7, batches, scores, labels) == .30


def test_exact_online_decisions_match_naive_window_under_drift():
    rng = np.random.default_rng(74)
    time = rng.integers(7, 138, size=900)
    labels = rng.random(len(time)) < .3
    scores = np.clip(rng.random(len(time))*.4 + time/500, 0, 1).round(6)
    batches = [np.flatnonzero(time == tick) for tick in range(144)]
    init = risk.initial(*pairs(100))
    ctrl = risk.Controller(init)
    for tick in range(7, 145):
        cut = ctrl.advance(tick, batches, scores, labels)
        now = (time+7 <= tick) & (time+7 > tick-risk.WINDOW)
        pos, neg = sum(labels[now]), sum(~labels[now])
        assert (ctrl.positives, ctrl.negatives) == (pos, neg)
        expected = risk.initial(scores[now], labels[now]) if min(pos, neg) >= risk.MIN_CLASS else init
        assert cut == expected["threshold"] and ctrl.feasible == expected["feasible"]


def test_static_baselines_do_not_consume_feedback():
    for record in (.18, risk.initial(*pairs(70, .18))):
        ctrl = risk.Controller(record, online=False)
        for tick in range(7, 143):
            assert ctrl.advance(tick, None, None, None) == .18
        with pytest.raises(ValueError, match="clock"):
            ctrl.advance(tick, None, None, None)
    with pytest.raises(ValueError, match="fixed"):
        risk.Controller(.11)


def test_lookup_is_identical_to_fixed_operating_point():
    rng = np.random.default_rng(3197)
    probabilities = rng.dirichlet(np.ones(9), size=(5, 2))
    value = risk.Value(probabilities)
    state = rng.integers(0, len(probabilities), 500)
    p = np.linspace(0., 1., 500)
    for cut in (risk.GRID[0], .0525, .5, risk.GRID[-1]):
        reference = FixedValue(probabilities, cut)
        np.testing.assert_array_equal(value.expected(state, p, cut), reference.expected(state, p))


@pytest.mark.parametrize("bad", ("fraction", "types", "support", "shapes"))
def test_invalid_initialization(bad):
    p, y = pairs(100)
    if bad == "fraction":
        p[1] = 1.1
    if bad == "types":
        y = y.astype(int)
    if bad == "support":
        y[:] = False
    if bad == "shapes":
        p = p[1:]
    with pytest.raises(ValueError):
        risk.initial(p, y)


def test_released_histograms_cover_entire_calibration_fleet():
    source = risk.coverage.data
    daily = source.manifest("dev")["panels"]
    support = sum(daily[d]["candidates"] for d in source.CAL)
    records = risk.read()
    assert set(records) == {(t, p) for t in risk.coverage.TASKS for p in risk.coverage.PROFILES}
    for v in records.values():
        assert v["positives"]+v["negatives"] == support
        assert v["threshold"] in risk.GRID
        assert v["feasible"] == (v["corrected_fnr"] <= .10 and v["corrected_fpr"] <= .80)
