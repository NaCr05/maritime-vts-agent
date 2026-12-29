"""Separation of the fixed classifier, policy randomness and retrospective scoring."""
from dataclasses import replace

import numpy as np
import pytest

from docs.scheduling.verify import Ledger, roc_counts
from src.agent_rl.scheduling import benchmark as b, env, train as t
from src.agent_rl.traffic import data, prior
from src.agent_rl.recurrent import controller as c, encoder


@pytest.fixture
def desk():
    records = [data.Record(str(i), "N24W084", 7 + i % 6, "4" * 10 + "000.3.44.0" * 5
                           + ("0" if i % 2 else ".") * 20, i % 3 == 0) for i in range(720)]
    shared, tables, models = b.old.read_lock()
    p = encoder.encode(prior.prepare(records), shared)
    original = models["slow", "tight", 11]["rec_soft"]
    return p, tables["slow"], t.frozen(original)


@pytest.mark.parametrize("profile", t.PROFILES)
@pytest.mark.parametrize("greedy", [False, True])
def test_schedule_and_operational_threshold_are_separate(desk, profile, greedy):
    panel, table, actor = desk
    outputs = []
    for threshold in (0., .1, 1.):
        r, path = env.rollout(panel, "slow", profile, 70, table, actor, threshold,
                              trace=True, greedy=greedy)
        audit = Ledger()
        audit(panel, "slow", profile, 70, threshold, r, path)
        assert audit.count == 1 and r["queries"] == 720 // t.PROFILES[profile]
        outputs.append((r, path))
    assert outputs[0][0]["miss"] == 0 and outputs[-1][0]["false_alarm"] == 0
    base, first = outputs[0]
    for row, other in outputs[1:]:
        assert row["roc_fp"] == base["roc_fp"]
        np.testing.assert_array_equal(first.risk, other.risk)
        np.testing.assert_array_equal(first.stop, other.stop)
        assert [e[:4] for e in first.ledger] == [e[:4] for e in other.ledger]


def test_future_labels_and_evaluation_group_never_route_traffic(desk):
    panel, table, actor = desk
    a = panel.day
    for d in (replace(a, scored=~a.scored), replace(a, labels={"slow": ~a.labels["slow"]})):
        _, path = env.rollout(panel, "slow", "tight", 87, table, actor, .13, trace=True)
        _, changed = env.rollout(replace(panel, day=d), "slow", "tight", 87, table, actor,
                                 .13, trace=True)
        assert changed.ledger == path.ledger
        np.testing.assert_array_equal(path.risk, changed.risk)


def test_only_query_and_wait_receive_gradients(desk):
    panel, table, actor = desk
    r, path = env.rollout(panel, "slow", "tight", 71, table, actor, .1,
                          rng=np.random.default_rng(4))
    assert path.scores.shape[1:] == (2, c.WIDTH) and "roc_fp" not in r
    assert np.all(np.any(path.scores != 0, axis=(0, 2)))
    adjusted, cost = t.credit(path, panel, "slow", .1)
    assert np.isclose(cost - r["loss"], (9 - 4) * r["full_miss"])
    assert np.isclose(adjusted.shaped.sum() + cost, path.shaped.sum() + r["loss"])
    original = c.initial(4, (0, 0))
    original[0][2] = 100
    assert t.frozen(original)[0].shape == actor[0].shape
    with pytest.raises(ValueError):
        env.rollout(panel, "slow", "tight", 71, table, original, .1)


@pytest.mark.parametrize("values, expected", [
    ([10, 10, 10], [1/3]*3), ([10, 5, 4], [2/3, 1/6, 1/6]), ([1, 9, 9], [1/6, 5/12, 5/12])])
def test_worst_of_three(values, expected):
    np.testing.assert_allclose(t.tail_weights(values, True), expected)
    np.testing.assert_allclose(t.tail_weights(values, False), [1/3]*3)
    with pytest.raises(ValueError):
        t.tail_weights([1, np.nan, 1], True)


def test_independent_boundary_accounting():
    risk = np.array([.8, .7, .7, .7, .3, .7])
    y = np.array([1, 1, 0, 1, 0, 0], bool)
    scored = np.arange(6) < 3
    v = roc_counts(risk, y, scored)
    assert v["roc_tp"] == 1.8
    assert v["roc_bg_tp"] == v["roc_fp"] == v["roc_bg_fp"] == .8
