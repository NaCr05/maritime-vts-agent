"""Conservation, partial observability and policy gradient checks."""
from dataclasses import replace

import numpy as np
import pytest

from src.agent_rl.traffic import data, env, policy, prior, train


def panel(n=84, same=False):
    rng = np.random.default_rng(10)
    records = []
    for i in range(n):
        stream = "3" * 10 + "".join(rng.choice(list(".01234"), size=50))
        stream += ["." * 20, "0" * 20, "3" * 20][i % 3]
        records.append(data.Record(str(i), "N28W092", 7 if same else 7 + i % 4, stream, i % 2 == 0))
    return prior.prepare(records)


@pytest.mark.parametrize("task", ["slow", "sparse"])
@pytest.mark.parametrize("profile", ["medium", "tight"])
def test_clock_and_conservation(task, profile):
    day = panel(239)
    table = prior.fit([day], task)
    row, episode = env.rollout(day, task, profile, 4, table, rng=np.random.default_rng(8), trace=True)
    assert row["loss"] == pytest.approx(episode.charges.sum())
    assert episode.shaped.sum() == pytest.approx(table[day.observed[:, 0], 2].sum() - row["loss"])
    assert row["n"] == 120 and row["full_n"] == 239
    assert row["queries"] == 239 // env.PROFILES[profile] == row["quota"]
    assert np.isfinite(episode.scores).all() and np.all(episode.scores.any(axis=(0, 2)))
    retained = set()
    paid = np.zeros(len(day.arrival), int)
    total = waits = 0
    for now, grants, buyers, keep, alarms, cap in episode.ledger:
        live = retained | set(day.batches[now])
        assert set(buyers) <= live and len(set(buyers)) == grants
        assert set(keep).isdisjoint(alarms) and set(keep) | set(alarms) <= live
        assert len(keep) <= cap
        assert all(now - day.arrival[i] < 5 for i in keep)
        retained = set(keep)
        total += grants
        assert total == (day.arrival <= now).sum() // env.PROFILES[profile]
        paid[list(buyers)] += 1
        waits += len(keep)
    assert waits == row["full_ticks"] and not retained
    assert paid.max() <= 2 and paid[day.scored].sum() == row["scored_queries"]


def test_hidden_scoring_and_outcomes_cannot_change_actions():
    day = panel()
    table = prior.fit([day], "slow")
    initial, trace = env.rollout(day, "slow", "medium", 4, table, trace=True)
    changed = replace(day, scored=~day.scored, labels={"slow": ~day.labels["slow"]})
    row, second = env.rollout(changed, "slow", "medium", 4, table, trace=True)
    assert initial["loss"] != row["loss"] and trace.ledger == second.ledger
    np.testing.assert_array_equal(trace.states, second.states)
    np.testing.assert_array_equal(trace.charges[:14], second.charges[:14])
    assert initial["scored_queries"] + row["scored_queries"] == initial["queries"]


def test_prefix_and_unpaid_details_are_private():
    day = panel(same=True)
    table = prior.fit([day], "sparse")
    _, ref = env.rollout(day, "sparse", "medium", 2, table, trace=True)
    observed, detail = day.observed.copy(), day.detail.copy()
    observed[:, 1:] = 0
    detail[:] = 1
    paid = list(ref.ledger[0][2])
    detail[paid, 0] = day.detail[paid, 0]
    other = replace(day, observed=observed, detail=detail)
    _, changed = env.rollout(other, "sparse", "medium", 2, table, trace=True)
    assert changed.ledger[0] == ref.ledger[0]


def test_spending_and_fatigue_respond_to_earlier_actions():
    day = panel(300, same=True)
    table = prior.fit([day], "slow")
    wait = policy.BASE.copy()
    wait[1, 0] = 100
    stop = -wait
    first, busy = env.rollout(day, "slow", "medium", 2, table, wait, trace=True)
    second, light = env.rollout(day, "slow", "medium", 2, table, stop, trace=True)
    assert first["queries"] == second["queries"] == 50
    assert first["denied"] >= 156 and first["congestion"] > second["congestion"]
    assert second["full_ticks"] == 0 and second["idle"] > 0
    assert busy.ledger[1][-1] < busy.ledger[0][-1] and len(light.ledger) == 1
    assert busy.ledger[-1][0] == 12
    assert first["failures"] == second["failures"] > 0


def test_late_arrival_settles_at_midnight():
    records = [data.Record(str(i), "N28W092", 137, "3" * 80, True) for i in range(13)]
    day = prior.prepare(records)
    w = policy.BASE.copy()
    w[2, 0] = 50
    w[1, 0] = -50
    row, path = env.rollout(day, "slow", "tight", 5, prior.fit([day], "slow"), w, trace=True)
    assert row["queries"] == 1
    assert path.charges[144] == 13 and path.charges[138:144].sum() == 0


def test_rank_score_matches_finite_difference():
    logits = np.array([.1, -.2, .8, .7])
    order = np.array([2, 0, 1])

    def log_probability(v):
        z = np.exp(v)
        total = 0.
        for i in order:
            total += np.log(z[i] / z.sum())
            z[i] = 0.
        return total

    numerical = [(log_probability(logits + h) - log_probability(logits - h)) / 2e-6
                 for h in np.eye(4) * 1e-6]
    np.testing.assert_allclose(policy.pl_score(logits, order), numerical, atol=1e-8)


def test_distillation_uses_soft_preferences_and_handles_empty_slates():
    keys = np.tile([0, 1], 400)
    gain = np.zeros(prior.SIZE)
    rank = prior._distill(keys, keys * .05, gain)
    assert 0 < rank[1] - rank[0] < 1
    np.testing.assert_array_equal(prior._distill(keys[:1], keys[:1], gain), gain)


def test_critic_and_future_credit_stop_at_day_boundaries():
    x = np.ones((3, 15))
    a = env.Trajectory(None, x, np.array([0., 0., 2.]), None, [])
    b = env.Trajectory(None, x, np.zeros(3), None, [])
    adv, critic = train.advantages([a, b], np.zeros(15), 1)
    np.testing.assert_allclose(adv, [[2 * train.LAMBDA ** 2, 2 * train.LAMBDA, 2], [0, 0, 0]])
    assert critic.any()
    short, _ = train.advantages([a, b], np.zeros(15), 0)
    assert short[0, 0] == 0
    shifted, _ = train.advantages([a, b], critic, 1)
    assert not np.array_equal(shifted, adv)


def test_joint_update_from_serialized_initialization():
    day = panel()
    table = prior.fit([day], "slow")
    paths = []
    for horizon in (0, 1):
        fit = train.learn([day, day], [day, day], "slow", "tight", 42, table,
                          policy.BASE.tolist(), horizon=horizon, epochs=2)
        assert train.select(fit["history"]) == fit["choice"]
        item = fit["history"][-1]
        assert item["updates"] == 2 and any(item["critic"])
        weights = np.array(item["weights"])
        assert np.all(weights.any(axis=1))
        paths.append(weights)
    assert not np.allclose(*paths)
    with pytest.raises(ValueError):
        train.objective({"n": 0})
