"""Posterior, distributional robustness, calibration and decisions under common faults."""
from dataclasses import replace

import numpy as np
import pytest

from src.agent_rl.belief import benchmark as b, control, fit, flow, model
from src.agent_rl.recurrent.encoder import Panel
from src.agent_rl.traffic import data, prior


def sample():
    rng = np.random.default_rng(187)
    trace = ["2"*10 + "".join(rng.choice(list("..023"), size=70)) for _ in range(432)]
    rows = [data.Record(f"c20260105{i:04}", "N32W120", 7 if i < 288 else 12+i%12, v, i%3 == 0)
            for i,v in enumerate(trace)]
    day = prior.prepare(rows)
    panel = Panel(day, rng.uniform(.01,.65,(len(rows),6,5)), np.zeros(144))
    table = prior.fit([day], "slow")
    law = model.Filter(model.observation_law([day], "slow"))
    return panel, table, law


def test_information_is_expected_before_reveal():
    counts = np.full((6*27, 2, 9), 1/9)
    flat = model.Filter(counts)
    assert np.max(flat.gain) < 1e-12
    counts[:,0,0] += .1
    counts[:,0,1] -= .1
    counts[:,1,1] += .1
    counts[:,1,0] -= .1
    updated = model.Filter(counts)
    direct = np.sum(.5*counts[0] * np.log(counts[0]/counts[0].mean(axis=0)))
    assert updated.gain[0,100] == pytest.approx(.85*direct)
    assert updated.gain[0,0] < 1e-12 and updated.gain[0,200] < 1e-12
    assert updated.log_ratio[0,0] == pytest.approx(np.log(counts[0,1,0]/counts[0,0,0]))
    with pytest.raises(ValueError):
        model.Filter(counts*.5)


def test_adversary_and_erm_control():
    x = np.ones((50,3))
    x[:,1] = -1.
    y = np.arange(50) >= 40
    ctx = y.astype(int)
    a = model.fit(x,y,ctx,False)
    d = model.fit(x,y,ctx,True)
    np.testing.assert_allclose(a["mass"], [.8,.2])
    assert min(d["mass"]) > 0
    assert sum(d["mass"]) == pytest.approx(1.)
    assert not np.allclose(a["weights"], d["weights"])
    assert model.mix(np.array([.2,.9]),np.ones(2)/2)[1] > .5


def test_adaptive_cutoffs_change_with_support():
    idx = np.repeat(np.arange(4),600)
    score = (idx + np.tile(np.arange(600)/600,4))/4
    labels = np.arange(len(idx))%3 != 0
    mask = np.arange(len(idx))%2 == 0
    rules = model.adaptive(score,labels,mask,idx)
    assert all(r["n"] == 400 for r in rules)
    assert all(x["threshold"] < y["threshold"] for x,y in zip(rules,rules[1:]))
    for i,r in enumerate(rules):
        assert r["threshold"] == min(l["cutoff"] for l in r["limits"])
        for pop in (mask,~mask):
            assert (score[(idx==i)&labels&pop] >= r["threshold"]).mean() >= .92
    empty = model.adaptive(score,labels,mask,idx*0)
    assert empty[1]["n"] == 0
    assert empty[1]["threshold"] == model.boundary(score,labels,mask)["threshold"]


def test_only_arrival_size_and_stop_route_thresholds():
    group,_,_ = sample()
    d = group.day
    age = np.arange(len(d.arrival))%6
    codes = model.context(d,age)
    assert set(codes) == {0,1,2,3}
    change = replace(d, labels={}, scored=~d.scored, detail=None)
    np.testing.assert_array_equal(model.context(change,age), codes)


@pytest.mark.parametrize("p", flow.PROFILES)
def test_no_truth_or_mask_or_unpurchased_information(p):
    panel,table,law = sample()
    day = panel.day
    def play(group):
        return flow.rollout(group,"slow",p,4021,table,law,flow.INITIAL,trace=True)
    row,a = play(panel)
    hidden = np.full_like(day.detail, 9999)
    failed = np.random.default_rng(4021).random(hidden.shape) < .15
    for tick,k,ids,_,_ in a.ledger:
        assert len(ids) == k
        age = tick-day.arrival[ids]
        hit = ~failed[ids,age]
        hidden[ids[hit],age[hit]] = day.detail[ids[hit],age[hit]]
    alt = replace(day,detail=hidden,labels={},scored=~day.scored)
    _,copy = play(replace(panel,day=alt))
    for key in ("stop","belief","replies","information","risk"):
        np.testing.assert_array_equal(getattr(a,key),getattr(copy,key))
    for i,j in zip(a.ledger, copy.ledger, strict=True):
        np.testing.assert_array_equal(i[2],j[2])
        np.testing.assert_array_equal(i[3],j[3])
    assert row["queries"] == row["quota"] == len(day.arrival)//flow.PROFILES[p]
    assert row["information"] > 0


def test_terminal_features_mask_future_and_preserve_legacy_block():
    group,table,law = sample()
    _,path = flow.rollout(group,"slow","tight",417,table,law,flow.SUPERVISED)
    design = model.design(group,path)
    np.testing.assert_array_equal(design[:,:-12], fit.rank.features(group,path))
    future = np.arange(6) > path.stop[:,None]
    d = replace(group.day, observed=np.where(future,0,group.day.observed))
    altered = replace(group,day=d,forecasts=np.where(future[:,:,None],25,group.forecasts))
    np.testing.assert_array_equal(model.design(altered,path),design)


def test_full_episode_updates_and_ablation():
    seed = b.SEEDS[1]
    actor = flow.INITIAL.copy()
    history = []
    for i,_,direction in control.candidates(seed):
        costs = [[.2,.4],[.1,.1]]
        history.append(dict(index=i,costs=costs))
        actor = control.update(actor,direction,costs)
    saved = dict(steps=history,actor=actor.tolist())
    restored = control.restore(seed,saved)
    assert not np.array_equal(restored,flow.INITIAL)
    policies = control.actors(restored)
    assert not policies["belief"][:,-1].any()
    np.testing.assert_array_equal(policies["belief"][:,:-1],restored[:,:-1])
    assert not flow.SUPERVISED.any()
    saved["actor"][0][1] += .1
    with pytest.raises(ValueError):
        control.restore(seed,saved)


def test_rows_and_prespecified_splits(tmp_path):
    axes = (b.split.TRAIN,b.split.CAL,b.split.LEARN,b.split.VALID,b.DAYS)
    assert all(max(x)<min(y) for x,y in zip(axes,axes[1:]))
    assert len(set(d[:7] for d in b.DAYS)) >= 2
    item = dict(mode="day",task="slow",day=b.DAYS[0],information=.2,ticks=123,roc_tp=.9)
    path = tmp_path/"samples.csv"
    b.write_rows(path,[item])
    assert b.read_rows(path) == [item]
