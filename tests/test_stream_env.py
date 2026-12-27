"""Causality, shared faults, action legality and delayed settlement on AIS replays."""
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from src.agent_rl.stream.env import Detail, Prices, SCENARIOS, Stream, failure, target


def case(minutes):
    assert len(minutes) == 80
    return SimpleNamespace(case_id="s00001", minutes=minutes)


@pytest.mark.parametrize("tick", range(6))
def test_observation_depends_only_on_revealed_prefix(tick):
    # The unobserved suffix differs everywhere, including the held-out label.
    prefix = "3..001.2.." * (tick + 1)
    a, b = [Stream(case(prefix.ljust(80, fill)), "slow", 0, Prices(failure=0))
            for fill in ("0", ".")]
    for _ in range(tick):
        assert a.state == b.state
        assert a.act("wait") == b.act("wait") == 20
    assert a.state == b.state
    assert a.act("query") == b.act("query") == 30
    assert a.state == b.state and a.state.tick == tick
    assert a.state.detail == Detail(reports=5, low=2, last=2, silence=2)
    assert a.cost == b.cost and a.outcome is b.outcome is None
    if tick < 5:
        a.act("wait")
        b.act("wait")
        assert a.state.bulletins[-1] == "below3"
        assert b.state.bulletins[-1] == "silent"
        assert a.state.detail is b.state.detail is None
    else:
        assert set(a.state.legal) == {"alert", "clear"}


def test_free_bulletin_hides_exact_reports_until_paid_query():
    a, b = [Stream(case(block + "." * 70), "sparse", 1) for block in ("3000......", "4444444444")]
    assert a.state == b.state and a.state.bulletins == ("moving",)
    original = a.state
    with pytest.raises(FrozenInstanceError):
        original.bulletins = ()
    a.act("query")
    b.act("query")
    assert original.replies == ()
    assert a.state.detail == Detail(4, 3, 0, 6)
    assert b.state.detail == Detail(10, 0, 4, 0)
    a.act("wait")
    a.act("query")
    assert a.state.detail == Detail(0, 0, None, 10)
    assert a.state.replies[0] == (0, Detail(4, 3, 0, 6))


def test_nominal_fault_tape_and_charges_are_shared_across_action_histories():
    prices = SCENARIOS["nominal"]
    assert prices.failure == 15
    # Pin the published deterministic tape mapping and its nested outage draws.
    nominal = {t for t in range(20) if failure("s00001", 0, t, prices)}
    outage = {t for t in range(20) if failure("s00001", 0, t, SCENARIOS["outage"])}
    assert nominal == {0, 2, 19} and nominal < outage
    a = Stream(case("4" * 80), "slow", 0)
    b = Stream(case("4" * 80), "sparse", 0)
    assert a.act("query") == 30 and a.state.detail == "failed"
    with pytest.raises(ValueError):
        a.act("query")
    assert a.cost == 30 and a.clock == 0
    for stream in (a, b):
        stream.act("wait")
        assert stream.state.detail is None
        stream.act("query")
        assert stream.state.detail == Detail(10, 0, 4, 0)
        stream.act("wait")
    assert (a.cost, b.cost) == (100, 70)
    assert "query" not in a.state.legal and "query" in b.state.legal
    with pytest.raises(ValueError):
        a.act("query")
    assert a.cost == 100


def test_deadline_allows_last_query_but_no_wait_or_premature_settlement():
    stream = Stream(case("4" * 50 + "2" * 10 + "." * 20), "sparse", 0, Prices(failure=0))
    with pytest.raises(ValueError):
        stream.advance()
    with pytest.raises(ValueError):
        stream.act("unknown")
    for _ in range(5):
        stream.act("wait")
    assert set(stream.state.legal) == {"query", "clear", "alert"}
    with pytest.raises(ValueError):
        stream.act("wait")
    assert stream.clock == 5 and stream.cost == 100
    stream.act("query")
    assert stream.state.detail == Detail(10, 0, 2, 0)
    stream.act("alert")
    assert stream.advance() == 0 and stream.outcome is None
    assert stream.advance() == 200 and stream.outcome is True
    assert stream.cost == 330


@pytest.mark.parametrize("positive, action, settlement", [
    (True, "clear", 4080), (True, "alert", 80), (False, "alert", 1000), (False, "clear", 0),
])
def test_early_decision_locks_until_tick_seven_and_delay_stops_at_decision(positive, action, settlement):
    stream = Stream(case("3" * 60 + ("0" if positive else "4") * 20), "slow", 0)
    stream.act("wait")
    stream.act("wait")
    frozen = stream.state
    assert stream.act(action) == 0
    for tick in range(2, 7):
        assert stream.clock == tick and stream.state == frozen
        assert stream.outcome is None and stream.cost == 40
        for denied in ("wait", "query", "alert", "clear"):
            with pytest.raises(ValueError):
                stream.act(denied)
        assert stream.advance() == (settlement if tick == 6 else 0)
    assert stream.clock == 7 and stream.state == frozen
    assert stream.outcome is positive and stream.cost == 40 + settlement
    with pytest.raises(ValueError):
        stream.advance()
    with pytest.raises(ValueError):
        stream.act(action)
    assert stream.cost == 40 + settlement


@pytest.mark.parametrize("task, tail, expected", [
    ("slow", "0" * 4 + "." * 16, False),
    ("slow", "0" * 4 + "1" * 15 + "0", True),
    ("sparse", "." * 15 + "0" * 5, False),
    ("sparse", "." * 15 + "3" * 4 + ".", True),
])
def test_scoring_uses_exactly_last_twenty_minutes(task, tail, expected):
    assert target("0" * 60 + tail, task) is expected
    assert target("." * 60 + tail, task) is expected


@pytest.mark.parametrize("scenario, query_fee, final_fee", [
    ("nominal", 30, 4040), ("outage", 90, 4040), ("high_risk", 30, 8080),
])
def test_scenario_fees_apply_to_failed_requests_and_delayed_misses(scenario, query_fee, final_fee):
    stream = Stream(case("3" * 60 + "0" * 20), "slow", 0, SCENARIOS[scenario])
    assert stream.act("query") == query_fee and stream.state.detail == "failed"
    assert stream.act("wait") == 20
    stream.act("clear")
    assert [stream.advance() for _ in range(6)] == [0] * 5 + [final_fee]
    assert stream.cost == query_fee + 20 + final_fee
