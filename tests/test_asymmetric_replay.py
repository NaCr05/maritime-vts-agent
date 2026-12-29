"""Causal gates, query accounting and cap interventions on synthetic arrivals."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.agent_rl.asymmetric import replay, stopping
from src.agent_rl.concurrent.data import Record
from src.agent_rl.deadline.policy import Choice
from src.agent_rl.listwise import stopping as previous
from src.agent_rl.preference import desk


def _worker(signals, paid):
    tick = len(signals) - 1
    assert all(t <= tick for t, _ in paid)
    legal = len(paid) < 2 and (not paid or paid[-1][0] < tick)
    stop = "A" if tick >= 3 or (paid and paid[-1][1]) else "C"
    return Choice("W" if tick < 3 else stop, stop, 100.,
                  50. if legal else None, .05 if legal else None)


def _records(times):
    return [Record(f"case-{t}", "N28W092", t, "2" * 80) for t in times]


def _buy(s):
    return 0


def _select(s):
    return 0 if s.required or s.issued in (2, 5) else desk.DEFER


@pytest.mark.parametrize("profile", desk.PROFILES)
@pytest.mark.parametrize("policy", [_select, _buy])
def test_free_path_matches_old_scheduler_and_native_obligations(profile, policy):
    group = _records([*range(7, 27), 62, 137])
    args = group, profile, "sparse", 29, _worker, policy
    old, ledger = previous.replay(*args)
    _, trace, _ = desk.replay(*args)
    rows, counts, times = replay.replay(*args, paced=False)
    assert all(r.pop("early") is False for r in rows)
    assert rows == old and ledger == dict(counts, exits=0)
    assert times == tuple(t for t, _, _, must, a in trace if not must and a != desk.DEFER)
    assert counts["mandatory"] == sum(must for _, _, _, must, _ in trace)


def test_pacer_only_vetoes_voluntary_purchases():
    assert [replay.target(i) for i in range(9)] == [0, 1, 2, 2, 3, 4, 5, 5, 6]
    optional = SimpleNamespace(actions=(-1, 0, 1), issued=3, required=0)
    required = SimpleNamespace(actions=(0, 1), issued=3, required=2)
    assert replay.choose(optional, _buy, 1, paced=True, cap=None) == 0
    assert replay.choose(optional, _buy, 2, paced=True, cap=None) == desk.DEFER
    assert replay.choose(optional, _buy, 1, paced=True, cap=1) == desk.DEFER
    assert replay.choose(optional, _select, 0, paced=True, cap=None) == desk.DEFER
    assert replay.choose(required, lambda s: 1, 2, paced=True, cap=0) == 1


def test_exact_matching_spends_every_credit_and_keeps_own_prefix(monkeypatch):
    monkeypatch.setattr("src.agent_rl.concurrent.env.failure", lambda *args: True)
    args = _records(range(7, 55, 4)), "medium", "slow", 53, _worker
    tracks = replay.compare(*args, {"buy": (_buy, None), "select": (_select, None)})
    assert tracks["free"]["buy"][2] == (7, 15, 23, 31, 39, 47)
    assert tracks["paced"]["buy"][2] == (7, 15, 31, 39, 47)
    assert tracks["matched"]["buy"][2] == (7, 15)
    assert tracks["matched"]["select"][2] == (15, 39)
    for name, (rows, ledger, times) in tracks["matched"].items():
        assert times == tracks["paced"][name][2][:2]
        assert ledger == dict(quota=6, mandatory=4)
        assert sum(r["queries"] for r in rows) == sum(r["failures"] for r in rows) == 6
    rows, ledger, times = replay.replay(*args, _buy, cap=0)
    assert times == () and ledger == dict(quota=6, mandatory=6)
    assert sum(r["queries"] for r in rows) == 6


def test_matching_rejects_a_modified_query_time(monkeypatch):
    original = replay.replay

    def changed(*args, **kwargs):
        rows, ledger, times = original(*args, **kwargs)
        if kwargs.get("cap") is not None:
            times = tuple(t + 1 for t in times)
        return rows, ledger, times

    monkeypatch.setattr(replay, "replay", changed)
    with pytest.raises(ValueError, match="prefix"):
        replay.compare(_records(range(7, 55, 4)), "medium", "slow", 53, _worker,
                       {"buy": (_buy, None), "select": (_select, None)})


@pytest.mark.parametrize("cap,paced", [(-1, True), (True, True), (1., True), (0, False), (2, True)])
def test_invalid_or_unreachable_cap(cap, paced):
    with pytest.raises(ValueError, match="cap"):
        replay.replay(_records([7]), "tight", "slow", 83, _worker, _buy, paced=paced, cap=cap)


def test_support_wilson_margin_and_gain_protection():
    z2 = 1.645 ** 2
    assert stopping.upper(0, 100) == pytest.approx(z2 / (100 + z2))
    assert stopping.upper(1, 100) == pytest.approx(.043586500045)
    assert stopping.upper(100, 100) == pytest.approx(1.)
    for errors, n in ((1, 0), (0, 0), (3, 2), (-1, 3)):
        with pytest.raises(ValueError):
            stopping.upper(errors, n)
    key = (2, (2, 2), "C", -1)
    rare = (2, (3, 3), "C", -1)
    rows = [(rare, .5, 0)] * (stopping.SUPPORT - 1) + [(key, .5, 0)] * 100
    table, n = stopping.estimate(rows)
    assert n == len(rows) and set(table) == {key}
    assert table[key] == pytest.approx((100, 0, z2 / (100 + z2), .5 * 100 / (100 + stopping.SUPPORT)))
    assert stopping.wrap(_worker, table, .03, 0.)((2, 2), ()).fallback == "C"
    assert stopping.wrap(_worker, table, .01, .15)((2, 2), ()).fallback == "W"
    negative, _ = stopping.estimate([(key, -.5, 0)] * 100)
    assert stopping.wrap(_worker, negative, .03, .15)((2, 2), ()).fallback == "W"
    with pytest.raises(ValueError, match="ceiling"):
        stopping.wrap(_worker, table, .15, .03)


@pytest.mark.parametrize("failed", [False, True])
def test_independent_clear_and_alert_gates_recompute_after_a_paid_reply(monkeypatch, failed):
    monkeypatch.setattr("src.agent_rl.concurrent.env.failure", lambda *args: failed)
    clear, alert = (2, (2, 2), "C", 0), (2, (2, 2), "A", 1)
    table, _ = stopping.estimate([(clear, .3, 0)] * 100 + [(alert, .3, 0)] * 99 + [(alert, .3, 1)])
    assert table[clear][2] < .03 < table[alert][2] < .06
    for limits, should_stop in [((.03, 0.), failed), ((0., .06), not failed)]:
        gate = stopping.wrap(_worker, table, *limits)
        assert gate((2, 2), ()).fallback == "W"
        # Delay buying until the second observation. The gate must use the new reply.
        rows, ledger, paid = replay.replay(_records([7]), "tight", "slow", 29, _worker,
                                          lambda s: 0 if s.now > 7 else desk.DEFER, gate)
        row, = rows
        assert paid == (8,) and ledger["quota"] == row["queries"] == 1
        assert row["failures"] == int(failed)
        assert row["early"] == should_stop and row["tick"] == (1 if should_stop else 3)
        if should_stop:
            assert row["alert"] == (not failed)


@pytest.mark.parametrize("reverse", [False, True])
def test_training_keys_exclude_later_payments_and_targets(monkeypatch, reverse):
    # A reply appears only at tick 3. It cannot enter either earlier wait key.
    monkeypatch.setattr(stopping.learning, "behavior", lambda q, coin: q.actions[0])
    monkeypatch.setattr("src.agent_rl.concurrent.env.failure", lambda *a: False)

    def worker(signals, paid):
        c = _worker(signals, paid)
        return replace(c, stop="A" if c.stop == "C" else "C") if reverse else c

    row, = _records([7])
    positive = replace(row, minutes=row.minutes[:60] + "0" * 20)
    a, b = [list(stopping.samples([r], "slow", "tight", worker, 7, 0)) for r in (row, positive)]
    direction = "A" if reverse else "C"
    assert [k for k, _, _ in a] == [k for k, _, _ in b] == [
        (2, (2, 2), direction, -1), (3, (2, 2, 2), direction, -1)]
    assert [error for _, _, error in a] == [int(reverse)] * 2
    assert [error for _, _, error in b] == [int(not reverse)] * 2
    assert [v for _, v, _ in a] == pytest.approx([-.96, -.98] if reverse else [1.04, 1.02])
    assert [v for _, v, _ in b] == pytest.approx([4.12, 4.06] if reverse else [-3.88, -3.94])


def test_persistent_miss_does_not_count_as_an_added_error():
    def clear(signals, paid):
        return replace(_worker(signals, paid), stop="C")

    row, = _records([7])
    positive = replace(row, minutes=row.minutes[:60] + "0" * 20)
    samples = list(stopping.samples([positive], "slow", "tight", clear, 7, 0))
    assert [harm for _, _, harm in samples] == [0, 0]
    assert [gain for _, gain, _ in samples] == pytest.approx([.12, .06])


def test_online_gate_ignores_unrevealed_signals_and_future_arrivals(monkeypatch):
    monkeypatch.setattr("src.agent_rl.concurrent.env.failure", lambda *args: True)
    row, = _records([7])
    changed = replace(row, minutes=row.minutes[:20] + "0" * 60)
    keys = [(length, (2,) * length, "C", e) for length in (1, 2) for e in (-1, 0)]
    table, _ = stopping.estimate((k, .5, 0) for k in keys for _ in range(100))
    gate = stopping.wrap(_worker, table, .03, 0.)
    assert gate((2,), ()).fallback == "W"
    decisions = []
    for group in ([row], [changed, *_records(range(110, 138))]):
        rows, _, _ = replay.replay(group, "tight", "slow", 29, _worker, _select, gate)
        decisions.append(rows[0])
    first, second = decisions
    assert first["path"] == second["path"] == "WQC"
    assert first["tick"] == second["tick"] == 1
    assert not first["target"] and second["target"]


def test_diagnostics_include_misses_in_coverage_but_exclude_them_from_true_alert_wait():
    rows = [dict(target=y, alert=a, tick=t, early=e) for y, a, t, e in (
        (True, True, 3, True), (True, True, 4, False), (True, False, 1, True),
        (False, True, 2, True), (False, False, 4, True))]
    assert replay.diagnostics(rows) == dict(exits=4, clear_exits=2, alert_exits=2, early_misses=1,
                                            early_false=1, detected_ticks=7, by30=1, positive_ticks=8)
