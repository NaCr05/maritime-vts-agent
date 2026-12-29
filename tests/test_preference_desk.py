from dataclasses import replace
from random import Random

import numpy as np
import pytest

from src.agent_rl.concurrent.data import Record
from src.agent_rl.deadline.policy import Choice
from src.agent_rl.preference import desk, learning


def cohort(ticks, count=3):
    return [Record(f"{t}-{j}", "N28W088" if j else "N36W076", t, "3" * 60 + "0" * 20)
            for t in ticks for j in range(count)]


def worker(signals, paid):
    tick = len(signals) - 1
    legal = len(paid) < 2 and (not paid or paid[-1][0] < tick)
    stop = "A" if paid and paid[-1][1] else "C"
    return Choice("W" if tick < 5 else stop, stop, 100., 80. if legal else None,
                  .08 if legal else None)


@pytest.mark.parametrize("profile", desk.PROFILES)
@pytest.mark.parametrize("ticks", [[7], [137], [7, 8, 9, 64, 130, 137], range(7, 138)])
def test_prefix_and_close_under_opposing_policies(ticks, profile):
    batch = cohort(ticks)
    cap, period = desk.PROFILES[profile]
    rng = Random(4)
    for rule in (lambda s: s.actions[0], lambda s: s.actions[-1], lambda s: rng.choice(s.actions)):
        rows, trace, quota = desk.replay(batch, profile, "slow", 29, worker, rule)
        assert len(rows) == len(batch)
        assert sum(r["queries"] for r in rows) == quota == (len(ticks) + period - 1) // period
        assert sum(10 * r["tick"] for r in rows) <= 42 * len(batch)
        assert all(r["queries"] <= 2 and "QQ" not in r["path"] for r in rows)
        issued = used = spent = 0
        for now, balance, arrivals, mandatory, a in trace:
            if arrivals:
                issued += used % period == 0
                used += 1
            assert 0 <= balance == issued - spent <= cap
            if mandatory:
                assert a >= 0
            spent += max(mandatory, int(a >= 0))
        assert issued == spent


def test_no_future_occupancy_or_target_in_observation():
    first = cohort([7])
    other = [replace(r, minutes="3" * 30 + "." * 50) for r in first]
    a = desk.Desk(first, "tight", "slow", 29, worker)
    b = desk.Desk(other + cohort(range(10, 138)), "tight", "slow", 29, worker)
    for _ in range(3):
        a.advance()
        b.advance()
        assert a.observe() == b.observe()
        np.testing.assert_array_equal(learning.design(a.observe()), learning.design(b.observe()))
        a.step(desk.DEFER)
        b.step(desk.DEFER)


def test_spared_token_crosses_batches_and_clock_when_arrivals_end():
    rows, trace, quota = desk.replay(cohort([7, 8, 9]), "medium", "slow", 17, worker,
                                    lambda s: s.actions[0])
    assert quota == 2
    assert all(a == -1 for now, _, _, _, a in trace if now <= 9)
    assert sum(r["queries"] for r in rows) == 2
    assert any(r["first_query"] > 0 for r in rows)


def test_reject_invalid_action_and_empty_or_duplicate_roster():
    batch = cohort([7])
    for records in ([], batch + batch, cohort([138])):
        with pytest.raises(ValueError):
            desk.Desk(records, "tight", "slow", 29, worker)
    q = desk.Desk(batch, "medium", "slow", 53, worker)
    q.advance()
    with pytest.raises(ValueError):
        q.step(3)
    with pytest.raises(ValueError):
        q.advance()
    with pytest.raises(ValueError):
        q.check()


def test_failed_calls_count(monkeypatch):
    monkeypatch.setattr("src.agent_rl.concurrent.env.failure", lambda *a: True)
    rows, _, quota = desk.replay(cohort(range(9, 18)), "medium", "slow", 19,
                                 worker, learning.greedy)
    assert sum(r["failures"] for r in rows) == quota > 0


def test_no_artificial_later_effect_from_transferring_query_fees():
    def inert(signals, paid):
        return replace(worker(signals, paid), stop="C")
    trials = list(learning.collect(cohort(range(7, 24)), "tight", "slow", 29, inert, 4, 1.))
    assert trials
    assert all(not t.span and not np.ptp(t.current) and not np.ptp(t.later) for t in trials)


def test_full_rollouts_match_exact_tail_cache_and_leave_forks_unchanged():
    records = cohort(range(7, 31))
    seed = 12
    trials = list(learning.collect(records, "medium", "slow", 19, worker, seed, 1.))
    q = desk.Desk(records, "medium", "slow", 19, worker)
    rng = Random(seed)
    coins = [rng.random() for _ in range(desk.LAST + 1)]
    index = 0
    for now in range(desk.START, desk.LAST + 1):
        q.advance()
        if len(q.actions) > 1:
            before = q.observe()
            expected = learning.intervene(q, coins)
            actual = trials[index]
            assert before == q.observe()
            assert actual.span == expected.span
            np.testing.assert_array_equal(actual.current, expected.current)
            np.testing.assert_array_equal(actual.later, expected.later)
            index += 1
        q.step(learning.behavior(q, coins[now]))
    assert index == len(trials) > 0


def test_one_grant_can_displace_an_arrival_more_than_an_hour_later(monkeypatch):
    def newest(signals, paid):
        return replace(worker(signals, paid), value=1 / len(signals))
    monkeypatch.setattr("src.agent_rl.concurrent.env.failure", lambda *a: False)
    q = desk.Desk(cohort(range(7, 26)), "tight", "slow", 29, newest)
    q.advance()
    coins = [.99] * (desk.LAST + 1)
    # At tick 16 the two cash balances straddle the spending threshold.
    coins[16] = .28
    trial = learning.intervene(q, coins)
    assert trial.span >= 9 and trial.later[0] < trial.later[1]


def test_full_and_current_preferences_reverse_with_delayed_harm():
    t = learning.Trial(np.array([[0.], [1.]]), np.array([1., 0.]), np.array([0., 3.]), 9, 4)
    fitted = learning.learn([t])
    assert fitted["myopic"][0] > 0 > fitted["preference"][0]
    assert fitted["value"][0] < 0 and fitted["imitation"][0] < 0
    flipped = replace(t, x=t.x[::-1], current=t.current[::-1], later=t.later[::-1])
    for mode, v in learning.learn([flipped]).items():
        np.testing.assert_array_equal(v, fitted[mode])
    with pytest.raises(ValueError):
        learning.learn([])
