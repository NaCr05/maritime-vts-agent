"""Causal checks on small fleets with known, reproducible fault tapes."""
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.agent_rl.credit import queue, world


@dataclass(frozen=True)
class Choice:
    value: float | None
    stop: str
    fallback: str
    raw: int | None = 300
    wait_gain: int = 1


def _ship(i, now=7, speed="2"):
    return SimpleNamespace(case_id=f"v{i}", zone="a", arrival=now, minutes=speed * 60 + "0" * 20)


def _fleet(first=1):
    # v3 waits, then outbids newcomers. The seventh arrival funds a
    # second query at tick 9, after the first one at tick 7 or 8.
    return [_ship(first), _ship(3, speed="3"), _ship(4), _ship(5),
            _ship(6, 9), _ship(7, 9), _ship(8, 9)]


def _act(signals, paid):
    if paid:
        stop = "A" if paid[-1][1] else "C"
        return Choice(None, stop, stop, None)
    if signals[0] == 3:
        return Choice(.3 if len(signals) > 1 else None, "C", "W" if len(signals) < 3 else "C")
    return Choice(.2, "C", "C")


def _snapshot(group, act=_act):
    q = queue.Queue(group, "slow", 29, "medium", act)
    now = group[0].arrival
    q.propose(now, q.arrive(now))
    return q


def _replay(group, grant):
    def decide(obs, offers):
        return len(offers) if grant or obs.now > 7 else 0

    return {r["vessel"]: r for r in queue.replay(group, "slow", 29, "medium", _act, decide)}


def test_forks_isolate_charges_denials_and_revealed_histories():
    q = _snapshot(_fleet())
    offer, = q.offers()
    trial = queue.intervene(q, offer)
    granted, denied = q.fork(), q.fork()
    paid = granted.step(1)[0]
    assert (paid.path, paid.denied) == ("QA", 0) and paid.paid
    assert denied.ledger.available() == (1, 16) and denied.left == 2
    refused = denied.step(0)[0]
    assert (refused.path, refused.denied, refused.paid) == ("C", 1, ())
    assert granted.ledger.available() == (0, 15) and granted.left == 1
    granted.propose(8, granted.arrive(8))
    assert len(granted.active[0].signals) == 2 and len(denied.active[0].signals) == 1
    assert all(not w.path and not w.denied and not w.paid for w in q.active)
    assert q.ledger.available() == (1, 16) and q.left == 2
    assert queue.intervene(q, offer) == trial
    with pytest.raises(ValueError, match="Infeasible"):
        q.step(2)


def test_displacement_reaches_both_present_and_later_ships():
    group = _fleet()
    q = _snapshot(group)
    t = queue.intervene(q, next(q.offers()))
    denied, granted = _replay(group, False), _replay(group, True)
    assert (denied["v3"]["path"], granted["v3"]["path"]) == ("WQA", "WWQA")
    assert (denied["v6"]["path"], granted["v6"]["path"]) == ("QA", "C")
    # Each prevented slow miss is worth 4 in replay plus 2 in training.
    assert (t.own, t.peers, t.later) == (5.97, -.06, -5.97)
    assert t.granted[0] == (1, 1, 0, 15, 0, 0, 0)
    assert t.denied[0] == (2, 1, 1, 15, 0, 0, 1)
    assert t.granted[1][1] == t.denied[1][1] + 1  # v3 still waiting
    assert world.contrast(t)[:7] == (-1, 0, -1, 0, 0, 0, -1)


def test_failed_attempt_still_spends_query_and_can_displace_later_ship():
    group = _fleet(first=0)  # v0 fails at offset 0 on tape 29
    q = _snapshot(group)
    t = queue.intervene(q, next(q.offers()))
    row = _replay(group, True)["v0"]
    assert (row["path"], row["queries"], row["failures"], row["loss"]) == ("QC", 1, 1, 4.03)
    assert t.own == -.03 and t.later == -5.97
    assert t.granted[0][2] == 0 and t.denied[0][2] == 1


def test_second_bid_keeps_first_grant_fixed_in_both_branches():
    q = _snapshot([_ship(i) for i in range(1, 8)])
    first, second = q.offers()
    assert (first.rank, second.rank) == (0, 1)
    t = queue.intervene(q, second)
    assert t.denied[0][:3] == (1, 0, 1) and t.granted[0][:3] == (0, 0, 0)
    assert t.peers == t.later == 0
    assert q.left == 2 and q.ledger.available()[0] == 2


def test_horizon_includes_last_arrival_and_finishes_its_waits_only():
    group = [_ship(i) for i in range(1, 5)]
    end = 7 + queue.HORIZON

    def trial(extra):
        q = _snapshot(group + extra)
        return queue.intervene(q, next(q.offers()))

    last = _ship(6, end, "3")
    t = trial([last])
    assert t.denied[-1][1] == t.granted[-1][1] == 1
    assert t.later != 0 and trial([]).later == 0
    assert trial([last, _ship(7, end + 1)]) == t


def test_final_utc_decision_zero_pads_world_and_still_settles():
    def wait(signals, paid):
        if signals[0] == 3 and not paid:
            return Choice(None, "C", "W") if len(signals) < 6 else Choice(.3, "C", "C")
        return Choice(None, "C", "C", None)

    group = [_ship(1, 137, "3"), *(_ship(i, 137) for i in range(2, 5))]
    t, = queue.trials([group], "slow", 29, "medium", wait, seed=3, rate=1.)
    assert t.observation.now == queue.LAST == 142 and t.observation.urgent == 1
    assert t.offer.tick == 5 and t.granted == t.denied == ((0,) * 7,) * queue.HORIZON
    rows = list(queue.replay(group, "slow", 29, "medium", wait, lambda obs, offers: 1))
    assert len(rows) == 4 and rows[-1]["path"] == "WWWWWQC"


def test_unseen_suffix_and_future_arrivals_do_not_change_live_inputs():
    group = _fleet()
    changed = [SimpleNamespace(**dict(vars(r), minutes=r.minutes[:10] + "4" * 70))
               for r in group[:4]]
    a, b = _snapshot(group), _snapshot(changed)
    assert a.obs == b.obs and tuple(a.offers()) == tuple(b.offers())
    left = queue.intervene(a, next(a.offers()))
    right = queue.intervene(b, next(b.offers()))
    assert left.own != right.own and left.later != right.later
    assert world.features(left.observation, left.offer) == world.features(right.observation, right.offer)
    assert a.step(1)[0].paid == b.step(1)[0].paid


def test_fitted_dynamics_and_diagnostics_use_paired_support():
    rows = []
    for i in (0, 1):
        q = _snapshot(_fleet(i))
        rows.append(queue.intervene(q, next(q.offers())))
    model = world.fit(rows)
    assert model.digest == world.fit(rows).digest
    for dynamics, columns in ((model.full, world.FULL), (model.reduced, world.CORE)):
        assert dynamics.transitions.shape == (len(dynamics.planning), queue.HORIZON * len(columns))
        np.testing.assert_allclose(dynamics.transitions @ dynamics.value, dynamics.planning, atol=1e-10)
    stats = world.diagnostics(model, rows)
    assert stats["events"] == stats["peer_changes"] == stats["future_changes"] == 2
    assert all(np.isfinite(v) for v in stats.values())
    with pytest.raises(ValueError, match="incomplete"):
        world.fit([replace(rows[0], denied=rows[0].denied[:-1])])


def test_dispatch_ablations_and_terminal_masks():
    q = _snapshot(_fleet())
    o, b = q.obs, next(q.offers())
    x = world.features(o, b)
    short = world.features(o, b, False)
    changed = replace(o, calls=2, waits=0, urgent=1)
    assert world.features(changed, b, False) == short == x[:len(short)]
    assert world.features(changed, b) != x

    def constant(n, value):
        return (value,) + (0.,) * (n - 1)

    def dynamics(n, value):
        weights = constant(n, value)
        return world.Dynamics(np.array(weights)[:, None], np.ones(1), weights)

    # Own +.2, peer -.15, full future -.15, reduced future +.1.
    full = dynamics(len(x), -.15)
    core = dynamics(len(short), .1)
    model = world.Credit(constant(len(x), 0.), constant(len(x), -.15), full, core, "")
    assert {m: model.policy(m, 0.)(o, (b,)) for m in world.VARIANTS} == {
        "joint": 0, "myopic": 1, "local_credit": 1, "no_resource": 1}
    assert model.parts(replace(o, active=1), b)[1] == 0
    assert model.parts(replace(o, now=136), b)[2] == -.15
    assert model.parts(replace(o, now=137), b)[2] == 0
    # At .1 only the local credit and reduced future clear the threshold.
    assert {m: model.policy(m, .1)(o, (b,)) for m in world.VARIANTS} == {
        "joint": 0, "myopic": 0, "local_credit": 1, "no_resource": 1}
    assert model.policy("local_credit", .2)(o, (b,)) == 0  # tie favors fewer purchases
    with pytest.raises(ValueError, match="Unknown"):
        model.policy("unknown", 0.)


def test_both_heads_feed_one_shortlist_without_reopening_closed_bids(monkeypatch):
    monkeypatch.setattr(queue.gain, "features", lambda signals, paid, c: signals[0])

    def predict(signal):
        direct, staged = {1: (110, -5), 2: (-10, 240), 3: (0, -5)}[signal]
        return SimpleNamespace(direct=direct, value=lambda: staged)

    act = queue.worker(_act, predict)
    assert act((1,), ()).value == .11
    assert act((2,), ()).value == .24
    assert act((3,), ()).value is None
    assert act((2,), ((0, 0),)).value is None


def test_dispatch_keeps_profitable_prefix_and_breaks_ties_early():
    q = _snapshot([_ship(i) for i in range(1, 8)])
    offers = tuple(q.offers())
    size = len(world.features(q.obs, offers[0]))
    zeros = (0.,) * size
    empty = world.Dynamics(np.zeros((size, 1)), np.zeros(1), zeros)
    # A negative marginal value on the first bid may be offset by the
    # second. Prefix allocation cannot grant the second bid on its own.
    rank = 6
    own = list(zeros)
    own[rank] = .3
    model = world.Credit(tuple(own), zeros, empty, empty, "")
    assert model.policy("joint", .3)(q.obs, offers) == 2
    assert model.policy("joint", .35)(q.obs, offers) == 0
    assert model.policy("joint", .5)(q.obs, (replace(offers[0], price=.6), offers[1])) == 1
