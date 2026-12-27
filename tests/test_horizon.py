"""Check AIS section proofs, query dependency chains and both oracle costs."""
from dataclasses import FrozenInstanceError, replace
from functools import lru_cache
from random import Random

import pytest

from src.agent_rl.hybrid.horizon import build, joint
from src.agent_rl.multitool.env import Case, Question


def _case(positive=True):
    # Six sections of ten rows. Two expensive counts are exactly half
    # the section, so marginal counts alone cannot establish alignment.
    sections = [(31, 31 if positive else 992), (1, 1 if positive else 2),
                (1023, 0), (1023, 2), (1, 0), (1, 2)]
    masks = tuple(x | (y << 10) for row in zip(*sections) for x, y in zip(row[::2], row[1::2]))
    return Case((9,), "2019-01", Question("anomaly", (20,) * 6), masks)


def test_odd_thirds_keep_exact_row_alignment_and_empty_halves():
    # Chronological sections [0:2], [2:5], empty, [5:6], [6:7], [7:9].
    a = [1, 0, 0, 1, 1, 1, 1, 1, 0]
    b = [0, 1, 0, 1, 1, 1, 0, 0, 1]
    thirds = [(0, 5), (5, 6), (6, 9)]
    masks = tuple(sum(v << j for j, v in enumerate(rows[start:end]))
                  for rows in (a, b) for start, end in thirds)
    case = Case((10,), "2019-02", Question("voyage", (5, 1, 3) * 2), masks)
    audit = build(case, "count", failure=0)
    state = audit.start(20)
    assert state.sizes == (2, 3, 0, 1, 1, 2)
    assert state.bounds == (0, 5) and 2 not in state.calls
    for i in state.calls:
        state = audit.step(state, i)
    assert state.bounds == (2, 4) and state.calls == (0, 5)
    assert state.cells[1].hit is True  # 2 + 2 > 3
    assert state.cells[4].hit is False
    for i in state.calls:
        state = audit.step(state, i)
    assert tuple(c.hit for c in state.cells) == (False, True, False, True, False, False)
    assert state.proof == audit.truth == "2"
    assert state.remaining == 13 and audit.min_calls == 7
    assert build(case, "repeat").truth == "yes"


def test_failed_join_does_not_disclose_overlap_and_backup_charges_again():
    audits = [build(_case(hit), "count", failure=1) for hit in (True, False)]
    states = [x.start(5) for x in audits]
    for expected, price, balance in [("scan", 1, 5), ("join", 2, 4), ("backup", 2, 2)]:
        assert states[0] == states[1]
        cell = states[0].cells[0]
        assert cell.hit is None and cell.stage == expected and cell.price == price
        assert states[0].remaining == balance
        states = [x.step(s, 0) for x, s in zip(audits, states)]
    assert [s.cells[0].hit for s in states] == [True, False]
    assert all(s.remaining == 0 and s.calls == () and s.proof is None for s in states)


def test_common_failure_tape_is_order_and_goal_independent():
    case = _case()
    count, repeat = [build(case, g, seed=42, failure=0.5) for g in ("count", "repeat")]

    def examine(audit, order):
        state = audit.start(20)
        for i in order:
            state = audit.step(state, i)
        return state

    x = examine(count, (0, 1, 5, 5, 0, 1))
    y = examine(count, (1, 1, 5, 5, 0, 0))
    assert x == y and hash(x) == hash(y)
    for i in (0, 1, 5):
        fail = Random(f"ais-join:42:9:2019-01:anomaly:{i}").random() < 0.5
        assert x.cells[i].stage == ("backup" if fail else "done")
        assert examine(repeat, (i, i)).cells[i] == x.cells[i]
    assert x.remaining == 13  # 3 scans, 1 expensive join and 2 cheap ones


def test_rejects_illegal_calls_and_stops_at_proof():
    a = build(_case(), "repeat", failure=0)
    state = a.start(2)
    with pytest.raises(FrozenInstanceError):
        state.remaining = 20
    for bad in (-1, 6, True, 0.0, "join"):
        with pytest.raises(ValueError):
            a.step(state, bad)
    partial = a.step(state, 0)
    assert partial.remaining == 1 and 0 not in partial.calls
    with pytest.raises(ValueError):
        a.step(partial, 0)
    state = a.step(a.start(15), 3)
    assert state.cells[3].stage == "done" and state.cells[3].price == 0
    with pytest.raises(ValueError):
        a.step(state, 3)
    state = a.step(a.step(state, 1), 1)
    assert state.proof == "yes" and not state.calls and state.remaining == 12
    with pytest.raises(ValueError):
        a.step(state, 0)
    with pytest.raises(ValueError):
        a.step(build(_case(), "count").start(3), 0)
    for bad in (-1, True, 1.1):
        with pytest.raises(ValueError):
            a.start(bad)
    for bad in (-0.1, float("nan"), 1.1):
        with pytest.raises(ValueError):
            build(_case(), "repeat", failure=bad)
    with pytest.raises(ValueError):
        build(_case(), "invalid")


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("goal", ["repeat", "count"])
@pytest.mark.parametrize("failure", [0, 1])
def test_minimum_matches_every_continuation(positive, goal, failure):
    audit = build(_case(positive), goal, failure=failure)
    truth = 3 if positive else 1
    answer = str(truth) if goal == "count" else ("yes" if positive else "no")

    @lru_cache(None)
    def enumerate_paths(state):
        low, high = state.bounds
        assert low <= truth <= high
        if state.proof is not None:
            assert state.proof == answer and state.calls == ()
            assert audit.minimum(state) == 0
            return 0, 0
        costs, calls = [], []
        for action in state.calls:
            child = audit.step(state, action)
            assert low <= child.bounds[0] <= child.bounds[1] <= high
            credits, steps = enumerate_paths(child)
            costs.append(state.remaining - child.remaining + credits)
            calls.append(1 + steps)
        assert audit.minimum(state) == min(costs)
        return min(costs), min(calls)

    # This cap exceeds the cost of all six maximal chains.
    credits, steps = enumerate_paths(audit.start(31))
    assert audit.truth == answer
    assert (audit.minimum(audit.start(0)), audit.min_calls) == (credits, steps)


@pytest.mark.parametrize("first,second", [(a, b) for a in (True, False) for b in (True, False)])
def test_joint_shared_budget_and_independent_evidence(first, second):
    anomaly = _case(first)
    voyage = replace(_case(second), question=Question("voyage", (20,) * 6))
    audit = joint(anomaly, voyage, seed=19, failure=0.5)
    solo = [build(case, "repeat", seed=19, failure=0.5) for case in (anomaly, voyage)]
    expected = "/".join("yes" if x else "no" for x in (first, second))
    assert audit.truth == expected
    assert audit.min_calls == sum(x.min_calls for x in solo)
    assert audit.minimum(audit.start(0)) == sum(x.minimum(x.start(0)) for x in solo)

    def play(order):
        state = audit.start(60)
        assert state.goal == state.kind == "joint" and state.sizes == (10,) * 12
        assert state.calls == tuple(range(12)) and state.bounds == (0, 12)
        singles = [x.start(60) for x in solo]
        for side in order:
            offset = side * 6
            while singles[side].calls:
                local = singles[side].calls[0]
                price = singles[side].cells[local].price
                before = state.remaining
                singles[side] = solo[side].step(singles[side], local)
                state = audit.step(state, offset + local)
                assert state.remaining == before - price
                assert state.cells[offset:offset + 6] == singles[side].cells
                assert audit.minimum(state) == sum(x.minimum(s) for x, s in zip(solo, singles))
                assert state.bounds == tuple(sum(pair) for pair in zip(*(s.bounds for s in singles)))
            if side == order[0]:
                assert state.proof is None and state.calls
                assert all(i // 6 != side for i in state.calls)
                with pytest.raises(ValueError):
                    audit.step(state, offset + 5)
        assert state.proof == expected and not state.calls
        return state

    assert play((0, 1)) == play((1, 0))


def test_joint_rejects_mismatched_sources():
    anomaly = _case()
    voyage = replace(anomaly, question=Question("voyage", (20,) * 6))
    for invalid in (anomaly, replace(voyage, vessels=(7,)), replace(voyage, month="2019-02"),
                    replace(voyage, question=Question("voyage", (21,) * 6))):
        with pytest.raises(ValueError):
            joint(anomaly, invalid)
    with pytest.raises(ValueError):
        joint(voyage, anomaly)
