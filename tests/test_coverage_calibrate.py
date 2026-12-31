"""Synthetic visibility, partial pooling, matched path and split tests."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.agent_rl.coverage import calibrate as c
from src.agent_rl.traffic import data, prior


def sample(i, arrival=10, zone="N36W076", minutes="3"*80):
    return data.Record(f"c20000101{i:04}", zone, arrival, minutes, False)


def context(*records):
    day = replace(prior.prepare(records), labels=None, detail=None, scored=None)
    zones = c.heads.temporal._zones(records, day)
    return c.design(zones, day, np.zeros((len(zones), 8)))


def test_coverage_is_leave_one_out_on_utc_ticks():
    focal = sample(1)
    second = sample(2, arrival=13, minutes="3"*10 + "."*10 + "3"*60)
    other = sample(3, zone="N40W076")
    x = context(focal, second, other)
    assert not np.any(x[0, :3, -2:])
    np.testing.assert_allclose(x[0, 3:, -2], np.log(2)/6)
    np.testing.assert_allclose(x[0, :, -1], [0, 0, 0, 0, 1/9, 0])
    np.testing.assert_array_equal(x[0], context(sample(1, minutes="."*80), second)[0])
    np.testing.assert_array_equal(x[0, :4], context(focal, sample(2, arrival=13))[0, :4])
    assert not np.any(x[2, :, -2:])


def test_grid_effects_satisfy_joint_penalized_score_equations():
    rng = np.random.default_rng(178)
    records = [sample(i, zone=f"N{20+4*(i%5)}W076", arrival=10+i%10) for i in range(200)]
    zones = [r.zone for r in records]
    x = c.design(zones, prior.prepare(records), rng.random((len(records), 8)))
    p = rng.uniform(.12, .6, (len(records), 6))
    y = (x[:, 0, 2] < .3) | (np.arange(len(records)) % 5 == 0)
    mapping = c.estimate(x, zones, p, y)
    beta = np.asarray(mapping["beta"])
    one_hot = np.asarray(zones)[:, None] == np.array(list(mapping["grid"]))
    effects = np.array(list(mapping["grid"].values()))
    q = c.sigmoid(c.model.logit(p) + x @ beta + (one_hot @ effects)[:, None])
    residual = (q-y[:, None])/6
    common_penalty = np.r_[.5, np.repeat(c.SHARED_PENALTY, len(beta)-1)]
    np.testing.assert_allclose((residual[:, :, None]*x).sum((0, 1)),
                               -common_penalty*beta, atol=1e-7)
    np.testing.assert_allclose(one_hot.T @ residual.sum(1), -c.GRID_PENALTY*effects, atol=1e-7)


def test_unseen_cells_back_off_and_extreme_corrections_are_bounded():
    x = context(sample(1), sample(2))
    p = np.broadcast_to(np.linspace(.05, .9, 6), (2, 6))
    mapping = dict(features=list(c.FEATURES), beta=[0.]*len(c.FEATURES), grid={"known": 50.})
    score = c.adjust(x, ["known", "unseen"], p, mapping)
    np.testing.assert_allclose(score[1], p[1])
    np.testing.assert_allclose(c.model.logit(score[0])-c.model.logit(p[0]), c.MAX_SHIFT)
    assert np.all(np.diff(score) > 0)


def test_invalid_context_and_constant_training_labels_fail_closed():
    day = prior.prepare([sample(1)])
    with pytest.raises(ValueError, match="Invalid coverage"):
        c.design(["z"], day, np.full((1, 8), np.nan))
    with pytest.raises(ValueError, match="training"):
        c.estimate(context(sample(1)), ["z"], np.ones((1, 6)), np.zeros(1, bool))


@pytest.mark.parametrize("overlap", ["CAL", "LEARN", "VALID", "DAYS"])
def test_disjoint_calibration_enforced_before_any_data_access(monkeypatch, overlap):
    monkeypatch.setattr(c.data, overlap, c.data.TRAIN)
    with pytest.raises(ValueError, match="leakage"):
        c.fit(None)


def test_cutoffs_share_supervised_paths_and_use_only_development(monkeypatch):
    for key, dates in (("TRAIN", ("fit",)), ("CAL", ("cut",))):
        monkeypatch.setattr(c.data, key, dates)
    y = np.arange(40) % 2 == 0
    day = SimpleNamespace(labels={t: y for t in c.TASKS}, scored=np.arange(40) < 20)
    x = context(*(sample(i) for i in range(40)))
    panel = SimpleNamespace(base=SimpleNamespace(day=day))
    used = []

    def public(date, models):
        assert date == "fit"
        return day, ["z"]*40, x, np.full((40, 6, 2), .5)

    def build(date, models, rules):
        assert date == "cut"
        return panel

    def rollout(base, task, profile, tape, table, law, actor):
        assert actor is c.flow.SUPERVISED
        path = object()
        used.append((task, profile, path))
        return {}, path

    def decision(group, task, path, table, head):
        assert group is panel and path is used[-1][2] and task == used[-1][0]
        return .2 + .6*y if head == "dual" else np.full(len(y), .45)

    monkeypatch.setattr(c, "_public", public)
    monkeypatch.setattr(c, "panel", build)
    monkeypatch.setattr(c.flow, "rollout", rollout)
    monkeypatch.setattr(c.heads, "decision", decision)
    tables = dict.fromkeys(c.TASKS)
    result = c.fit((((None, tables, tables),), None))
    assert len(result) == len(used) == 4
    for rules in result.values():
        assert rules["dual"]["feasible"] and not rules["global"]["feasible"]
        assert rules["dual"]["threshold"] == pytest.approx(.8)
        assert rules["global"]["threshold"] == .45
        assert rules["global"]["support"]["background"]["fpr"] == 1.
