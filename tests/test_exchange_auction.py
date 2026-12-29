"""Live constraints, causal histories and paired interventions on synthetic fleets."""
from dataclasses import replace

import numpy as np
import pytest

from src.agent_rl.concurrent.data import Record
from src.agent_rl.credit import queue
from src.agent_rl.deadline.policy import Choice
from src.agent_rl.exchange import auction, train


def fleet(n=7):
    return [Record(f"v{i if i < 2 else i + 1}", "N32W100", 7, ("3" if i == 0 else "2") * 60 + "0" * 20)
            for i in range(n)]


def act(signals, paid):
    if paid:
        stop = "A" if paid[-1][1] else "C"
        return Choice(stop, stop, 0., None, None)
    return Choice("C", "C", 0., 10., .4 if signals[-1] == 3 else .2)


def state(group=None, profile="medium", tape=29):
    q = queue.Queue(group or fleet(), "slow", tape, profile, act)
    q.propose(7, q.arrive(7))
    return q


def trial(q):
    return auction.counterfactual(q, [auction.snapshot(q.obs)], auction.options(q))


def test_substitution_with_failure_debits_two_real_attempts():
    q = state()
    assert auction.options(q) == ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2))
    for invalid in ((2, 2), (1, 0), (3,), (0, 1, 2)):
        with pytest.raises(ValueError):
            auction.prioritize(q, invalid)
    auction.prioritize(q, (0, 2))
    rows = q.step(2)
    assert [w.path for w in rows[:4]] == ["QC", "C", "QA", "C"]
    assert rows[0].failures == 1 and rows[1].denied == 1
    assert q.ledger.calls == 2 and q.left == 0
    assert auction.options(state(fleet(3))) == ()


def test_forked_benefits_and_predecision_features():
    q = state()
    sample = trial(q)
    # v0 fails, v1 and v3 can both prevent a six-unit training miss.
    assert sample.best == 5 and sample.swap
    assert sample.returns[:, 0].tolist() == [-.03, 5.97, 5.97, 5.94, 5.94, 11.94]
    assert not sample.returns[:, 1].any()
    assert q.order == list(range(7)) and all(not w.path and not w.paid for w in q.active)
    np.testing.assert_allclose(train.offset(sample.x), [.4, .2, .2, .6, .6, .4])
    group = [replace(r, minutes=r.minutes[:10] + "." * 70) for r in fleet()]
    group.append(Record("new", "N32W100", 8, "2" * 80))
    other = trial(state(group, tape=53))
    np.testing.assert_array_equal(sample.x, other.x)
    assert not np.array_equal(sample.returns, other.returns)


def test_token_intervention_reaches_next_cohort():
    group = fleet(4) + [replace(r, arrival=8, case_id="next" + r.case_id) for r in fleet(3)]
    q = state(group, profile="tight")
    sample = trial(q)
    assert np.count_nonzero(sample.returns[:, 1]) == 3
    assert (sample.returns[:, 2] == -.1).all()
    assert all(len(s) == 1 for s in auction.options(q))


def test_batched_replay_can_reassign_or_retain_without_new_bids():
    groups = [fleet(), [replace(r, case_id="b" + r.case_id, zone="N28W100") for r in fleet()]]
    seen = []
    def choose(x, auctions):
        seen.append(x.shape[:2])
        return [(1, 2), ()]

    counts = auction.Counts()
    rows = list(auction.replay(groups, "slow", 29, "medium", act, choose, counts))
    assert seen == [(12, 6)] and len(rows) == 14
    assert [r["vessel"] for r in rows if r["queries"]] == ["v1", "v3"]
    assert counts == auction.Counts(2, 2, 2, 1, 2)
    assert sum(r["denied"] for r in rows) == 12


def test_matches_prefix_replay_when_forced_even_with_waits():
    def wait(signals, paid):
        choice = act(signals, paid)
        return replace(choice, fallback="W") if not paid and len(signals) < 6 else choice

    group = fleet(12)
    old = queue.replay(group, "slow", 29, "tight", wait, lambda obs, offers: len(offers))
    new = auction.replay([group], "slow", 29, "tight", wait,
                         lambda x, auctions: [(0,) for _ in auctions], auction.Counts())
    assert list(old) == list(new)


def test_ablation_changes_are_local_to_the_intended_scores():
    actions = [((0,), (1,), (2,))]
    prediction = np.array([[.1, .3], [.3, .2], [.2, .4]])
    def first(mode, price=0.):
        return next(train.decide(prediction, actions, mode, price))
    assert first("fixed_order") == (0,)
    assert first("exchange") == (2,)
    assert first("myopic") == first("imitation") == (1,)
    assert first("linear", .6) == ()
    with pytest.raises(ValueError):
        first("unknown")


def test_learners_use_same_rows_and_produce_legal_dispatches():
    samples = [trial(state(tape=tape)) for tape in (29, 53, 83)]
    model = train.learn(samples, 11, 2)
    scores = list(train.diagnostics(samples, model))
    assert [s["model"] for s in scores] == ["exchange", "linear"]
    assert all(s["alternatives"] == 18 and s["gain_mae"] <= s["gain_rmse"] for s in scores)
    assert model.digest == train.learn(samples, 11, 2).digest
    assert model.digest != train.learn(samples, 23, 2).digest
    late = samples[0].x.copy()
    late[:, -1, 1] = 0.
    for name in ("exchange", "linear"):
        assert not model.predict(late, name)[:, 1].any()
    actions = auction.options(state())
    for mode in train.MODES:
        decision, = model.policy(mode, .1)(samples[0].x, [actions])
        assert decision in ((), *actions)
    with pytest.raises(ValueError):
        train.learn([], 11, 2)
