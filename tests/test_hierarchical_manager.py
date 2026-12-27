"""Exercise public high-level actions, actual tool charges, and option returns."""
from dataclasses import replace

import pytest

from src.agent_rl.hierarchical.manager import Manager, Option, execute, fit, options, play
from src.agent_rl.hybrid.horizon import HorizonState, joint
from src.agent_rl.multitool.env import Case, Question


def _audit(anomaly, voyage, *, vessel=5, failure=1.0):
    # Each section has ten samples. A hit or miss is known after a scan,
    # except j/x require a join with identical marginal counts and e costs two.
    masks = {"h": (1023, 1), "m": (0, 1), "j": (1, 1), "x": (1, 2), "e": (31, 31)}

    def case(kind, pattern):
        sides = zip(*(masks[key] for key in pattern))
        events = tuple(s[i] | (s[i + 1] << 10) for s in sides for i in (0, 2, 4))
        return Case((vessel,), "2020-11", Question(kind, (20,) * 6), events)

    return joint(case("anomaly", anomaly), case("voyage", voyage), failure=failure)


def _first(state):
    return state.calls[0]


WORKERS = {"joint": lambda s: s.calls[-1], "anomaly": _first, "voyage": _first}


def test_failure_is_paid_and_unused_allowance_returns_to_global_budget():
    audit = _audit("jhhhhh", "hhhhhh")
    for budget in (6, 7):
        state, indices = execute(audit.start(budget), audit.step, WORKERS, Option("anomaly", 2))
        assert indices == (0, 0) and state.cells[0].stage == "backup"
        assert state.remaining == budget - 2 and state.cells[0].hit is None

        state, indices = execute(state, audit.step, WORKERS, Option("voyage", 4))
        assert indices == (6, 7) and state.remaining == budget - 4
        assert {a.target for a in options(state)} == {"joint", "anomaly"}
        state, indices = execute(state, audit.step, WORKERS, Option("anomaly", state.remaining))
        assert state.remaining == 0 and not state.calls and state.cells[0].hit
        if budget == 6:
            assert indices == (0,) and state.proof is None
        else:
            assert indices == (0, 1) and state.proof == audit.truth == "yes/yes"


def test_block_is_skipped_if_only_its_two_credit_join_is_unaffordable():
    audit = _audit("hmmmme", "hhhhhh", failure=0)
    state, indices = execute(audit.start(7), audit.step, WORKERS, Option("anomaly", 6))
    assert indices == tuple(range(6)) and state.cells[5].price == 2
    assert options(state) == (Option("joint", 1), Option("voyage", 1))
    with pytest.raises(ValueError, match="allocation"):
        execute(state, audit.step, WORKERS, Option("anomaly", 1))


def test_failed_alignment_does_not_reveal_the_hidden_result_to_either_level():
    seen = []

    def spy(local):
        assert isinstance(local, HorizonState) and not hasattr(local, "_paths")
        assert local.kind == "anomaly" and local.goal == "repeat" and len(local.cells) == 6
        seen.append(local)
        return local.calls[0]

    before_backup, after_backup = [], []
    for i, marker in enumerate(("j", "x")):
        audit = _audit(marker + "hmmmm", "hhhhhh", vessel=100 + i)
        state, _ = execute(audit.start(8), audit.step, {"anomaly": spy}, Option("anomaly", 2))
        before_backup.append(state)
        end, _ = execute(state, audit.step, WORKERS, Option("anomaly", 2))
        after_backup.append(end.cells[0].hit)
    assert [s.remaining for s in seen] == [2, 1, 2, 1] and seen[:2] == seen[2:]
    assert before_backup[0] == before_backup[1]
    assert after_backup == [True, False]


def test_invalid_worker_scope_allocation_and_charge_are_rejected():
    audit = _audit("hhmmmm", "hhmmmm")
    state = audit.start(4)
    for cap in (0, 2.0, 3, 6):
        with pytest.raises(ValueError, match="allocation"):
            execute(state, audit.step, WORKERS, Option("anomaly", cap))
    for index in (True, -1, 6):
        with pytest.raises(ValueError, match="scope"):
            execute(state, audit.step, {"anomaly": lambda _: index}, Option("anomaly", 2))
    with pytest.raises(ValueError, match="charge"):
        execute(state, lambda s, i: replace(audit.step(s, i), remaining=2), WORKERS, Option("anomaly", 2))
    with pytest.raises(ValueError, match="legal"):
        Manager({}).choose(audit.start(0), "budget_only")


def test_backward_option_q_credits_a_later_success_and_learns_when_to_split(monkeypatch):
    front = _audit("hhmmmm", "hhmmmm")
    back = _audit("mmmmhh", "mmmmhh")
    split, teacher = fit([front], 4, WORKERS, seed=7, paths=12)
    flat, _ = fit([back], 4, WORKERS, seed=7, paths=12)
    # Local success after two scans has only a cost until the other block finishes.
    # The exhaustive first decision is sampled once per audit, despite repeated paths.
    assert split.values[4][Option("anomaly", 2)] == pytest.approx((0.92, 1))
    assert split.values[4][Option("joint", 4)] == pytest.approx((-0.08, 1))
    assert teacher.values[4][Option("joint", 4)] == (0.0, 1)
    assert front.start(4) == back.start(4)

    def forbidden(*args):
        raise AssertionError("The oracle may not run on a held-out vessel")

    monkeypatch.setattr(type(front), "minimum", forbidden)
    for policy, pattern, targets in ((split, "hhmmmm", ["anomaly", "voyage"]), (flat, "mmmmhh", ["joint"])):
        test = _audit(pattern, pattern, vessel=900)
        end, route = play(test, 4, WORKERS, policy)
        assert end.proof == "yes/yes" and [step[0] for step in route] == targets


def test_learned_order_and_allocation_and_inference_masks():
    def local(state):
        # A short allowance searches from the end, a longer one from the front.
        return state.calls[-1] if state.remaining <= 2 else state.calls[0]

    workers = dict(WORKERS, anomaly=local, voyage=local)
    # The voyage worker needs at least four credits of allowance to look
    # at both front sections. Starting with anomaly would leave only three.
    train = _audit("mmmmhh", "hhmmmm")
    policy, _ = fit([train], 5, workers, seed=7, paths=64)
    test = _audit("mmmmhh", "hhmmmm", vessel=901)
    end, route = play(test, 5, workers, policy)
    assert end.proof == "yes/yes" and end.remaining == 1
    assert route == [("voyage", 4, (6, 7)), ("anomaly", 2, (5, 4))]
    assert policy.choose(test.start(5), "order_only").cap == 5
    assert policy.choose(test.start(5), "budget_only").target == "anomaly"
    assert play(test, 5, workers, policy, "budget_only")[0].proof is None
