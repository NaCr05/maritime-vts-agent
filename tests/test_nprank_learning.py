"""Positive-tail calibration, pairwise derivatives and no-lookahead feature checks."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import binom

from src.agent_rl.nprank import rank as r


@pytest.mark.parametrize("n", [1, 10, 35, 36, 37, 100, 553, 591, 2136, 8197, 16000])
def test_maximal_order_index(n):
    k = r.order_index(n)
    assert binom.cdf(k-1, n, r.ALPHA) <= r.DELTA
    assert binom.cdf(k, n, r.ALPHA) > r.DELTA


@pytest.mark.parametrize("n,a,d", [(0, .1, .025), (10, 0, .01), (10, .1, 1)])
def test_order_support(n, a, d):
    with pytest.raises(ValueError):
        r.order_index(n, a, d)


def test_inclusive_cutoff_and_smaller_group_veto():
    scores = np.r_[np.full(500, .8), np.full(500, .4)]
    y = np.ones(1000, bool)
    mask = np.arange(1000) < 500
    result = r.calibrate(scores, y, mask)
    assert result["threshold"] == .4
    assert result["counts"]["tp"] == result["counts"]["bg_tp"] == 500
    y[505:] = False
    assert r.calibrate(scores, y, mask)["threshold"] == 0.
    with pytest.raises(ValueError):
        r.calibrate(scores, y, np.ones_like(y))


@pytest.mark.parametrize("weight", [0., r.RANK_WEIGHT])
def test_pair_derivative_handles_repeated_examples(weight):
    y = np.array([1, 1, 0, 0, 1, 0], bool)
    z = np.array([-4., -.3, 1., -.01, 2., 12.])
    a, b = np.array([0, 0, 1, 4]), np.array([2, 3, 5, 3])
    def score(x):
        return r.objective(x, y, a, b, weight)
    value, g = score(z)
    assert np.isfinite(value)
    for i in range(len(z)):
        e = np.eye(len(z))[i] * 1e-5
        assert g[i] == pytest.approx((score(z+e)[0]-score(z-e)[0])/2e-5, abs=1e-8)
    assert score(z + np.where(y, .5, -.5))[0] < value


def test_terminal_inputs_mask_later_messages_and_all_unobserved_detail():
    from types import SimpleNamespace

    from src.agent_rl.traffic.prior import Day

    obs = np.arange(24).reshape(4, 6) * r.prior.KINDS
    group = r.encoder.Panel(Day(np.arange(7, 11), obs, obs+1, np.array([0,1,0,1], bool),
                                {"slow": np.ones(4, bool)}, ()),
                            np.arange(120).reshape(4, 6, 5) / 120, np.zeros(144))
    path = SimpleNamespace(stop=np.array([0, 1, 3, 5]), risk=np.array([.1,.3,.8,.4]))
    x = r.features(group, path)
    later = np.arange(6) > path.stop[:, None]
    changed = replace(group, forecasts=np.where(later[..., None], 100, group.forecasts),
                      day=replace(group.day, observed=np.where(later, 0, obs), labels={},
                                  detail=np.zeros_like(obs), scored=~group.day.scored))
    np.testing.assert_array_equal(x, r.features(changed, path))
    path.stop[0] = 6
    with pytest.raises(ValueError):
        r.features(group, path)


def test_fit_keeps_only_development_statistics_and_is_deterministic(monkeypatch):
    monkeypatch.setattr(r, "EPOCHS", 4)
    monkeypatch.setattr(r, "PAIRS", 160)
    x = np.random.default_rng(1).normal(size=(200, 5))
    y = x[:, 3] > 0
    model = r.fit(x, y, 40, .3)
    assert model == r.fit(x, y, 40, .3)
    assert model["weights"] != r.fit(x, y, 40, 0.)["weights"]
    assert np.allclose(r.predict(x, model)[:4], r.predict(x[:4], model))
    with pytest.raises(ValueError):
        r.fit(x, y & False, 40, .3)
