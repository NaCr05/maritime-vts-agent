"""Counterfactual training, legal query masking and matched risk selection."""
import csv
import json

import numpy as np
import pytest

from src.agent_rl.stream import risk
from src.agent_rl.stream.data import Case, HELD_OUT, load
from src.agent_rl.stream.env import Prices, SCENARIOS, Stream
from src.agent_rl.stream.risk_benchmark import POLICIES, evaluate, run


def test_query_gate_uses_net_gain_and_exact_legal_mask():
    # A tied kNN neighborhood of 77 can round a constant sentinel downward.
    q = np.zeros((1, len(risk.PENALTIES), 5))
    q[:, :, 0:2] = (600, 700)
    q[:, :, 2] = risk.UNAVAILABLE
    q[:, :, 3] = ((40 / 77) * (77 * risk.UNAVAILABLE)) / 40
    assert q[0, 0, 3] < risk.UNAVAILABLE
    prices = Prices()
    assert (risk.choices(q, 5, prices, can_query=False) == risk.CLEAR).all()
    q[:, :, 3] = 50
    # Ungated Q wants the cheap query, but held-out returns predict zero gain.
    i = len(risk.PENALTIES)
    out = risk.choices(q, 5, prices, can_query=True)
    assert out[0, 0] == risk.QUERY and out[0, i] == risk.CLEAR
    q[:, :, 4] = 1
    assert risk.choices(q, 5, prices, can_query=True)[0, i] == risk.QUERY
    assert (risk.choices(q, 5, prices, can_query=False) == risk.CLEAR).all()


def test_out_of_fold_gains_score_the_action_chosen_before_the_label():
    prices = Prices(failure=0)
    # The first paid reply perfectly predicts the target on the training folds.
    # With free evidence alone the optimal classification is always alert.
    cases = [Case(str(i), ("3" + "0" * 9 if i % 2 else "3" * 10) + "3" * 70)
             for i in range(300)]
    y = np.arange(len(cases)) % 2 == 1
    codes = risk.histories(cases, 11, prices)
    train, held = np.arange(100, 300), np.arange(100)
    before = dict(risk._fold(codes, y, train, held, prices))[0, ()]
    y[held] = ~y[held]
    after = dict(risk._fold(codes, y, train, held, prices))[0, ()]
    assert (before[::2] == 970).all()
    assert (before[1::2] == -30).all()
    # Changing only held outcomes must not change the complement's decisions.
    assert (after[::2] == -4030 - np.array(risk.PENALTIES)).all()
    assert (after[1::2] == -30).all()


def test_cross_fit_preserves_vessel_boundaries():
    d = load()
    train = d["train"][:15]
    with pytest.raises(ValueError, match="Repeated"):
        risk.fit_risk(train + train, "slow", 11, Prices())
    with pytest.raises(ValueError, match="fold"):
        risk.fit_risk(train[:2], "slow", 11, Prices())


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_validation_and_public_online_actions_agree(scenario):
    d = load()
    prices = SCENARIOS[scenario]
    models = risk.fit_risk(d["train"][:120], "slow", 37, prices)
    # Include the history which previously triggered a repeat at the deadline.
    cases = d["validation"][:3] + [d["winter"][8]]
    ticks, calls, alerts = risk.validation_paths(models, cases, prices)
    act = risk.decide(models, prices)
    for i, case in enumerate(cases):
        for j in range(len(risk.RULES)):
            env = Stream(case, "slow", risk.VALIDATION_TAPE, prices)
            while env.alert is None:
                env.act(act(env.state, j))
            assert (env.state.tick, len(env.state.replies), env.alert) == (
                ticks[i, j], calls[i, j], alerts[i, j])


def test_penalty_changes_prediction_but_evaluation_keeps_native_prices():
    q = np.zeros((1, len(risk.PENALTIES), 5))
    # P(positive) = 0.15, so an extra two units of miss cost flips the decision.
    q[:, :, 0] = (4000 + np.array(risk.PENALTIES)) * 0.15
    q[:, :, 1] = 850
    choices = risk.choices(q, 5, Prices(delay=0), can_query=False)
    assert choices[0, 0] == risk.CLEAR and choices[0, 2] == risk.ALERT
    row = evaluate(Case("x", "3" * 60 + "0" * 20), "slow", "nominal", 29,
                   "risk_voi", lambda *_: "clear")
    assert row["loss"] == 4


def test_bypass_replans_with_refunded_budget_and_no_fake_reply():
    def act(state, policy, blocked):
        if state.tick < 3 and "query" in state.legal and not blocked:
            return "query"
        if state.tick < 2:
            return "wait"
        return "alert" if len(state.replies) == 2 else "clear"

    row = evaluate(Case("x", "3" * 60 + "0" * 20), "slow", "nominal", 29, "test", act)
    assert row["path"] == "QWQWA" and row["bypass"] == "WQWQA|QWWQA"
    assert row["waste"] == 2 and row["loss"] == 0.18


def test_validation_constraints_and_infeasible_fallback(monkeypatch):
    cases = [Case(str(i), "3" * 60 + ("0" if i < 10 else "3") * 20) for i in range(20)]
    a = np.zeros((len(cases), len(risk.RULES)), dtype=bool)
    a[:6, :] = True
    a[:12, 1] = True
    ticks = np.zeros_like(a, dtype=np.int8)
    monkeypatch.setattr(risk, "validation_paths", lambda *_: (ticks, ticks, a))
    best, audit = risk.select({}, cases, "slow", Prices())
    assert best["risk_rl"] == 1 and audit["risk_rl"]["feasible"]
    assert not audit["risk_voi"]["feasible"] and audit["risk_voi"]["fnr"] == 0.4
    assert audit["risk_rl"]["loss"] == 0.1
    a[:14, 1] = True  # 0.10 FPR excess beats 0.28 FNR excess.
    chosen, other = risk.select({}, cases, "slow", Prices())
    assert chosen["risk_rl"] == 1 and not other["risk_rl"]["feasible"]
    with pytest.raises(ValueError, match="both classes"):
        risk.select({}, cases[:10], "slow", Prices())


def test_small_benchmark_rejects_overlap_and_preserves_files(tmp_path):
    d = {s: cases[:40] for s, cases in load().items()}
    out = tmp_path / "trial"
    run(d, out, seeds=(11,), schedules={"nominal": (29,)}, draws=10)
    with (out / "paths.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 40 * len(HELD_OUT) * 2 * len(POLICIES)
    assert len(json.loads((out / "protocol.json").read_text())["settings"]) == 2
    with pytest.raises(FileExistsError):
        run(d, out)
    with pytest.raises(ValueError, match="disjoint"):
        run(dict(d, validation=d["train"]), tmp_path / "overlap")
