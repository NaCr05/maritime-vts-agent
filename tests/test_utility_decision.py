"""Test calibration, utility, policy reconstruction and anonymous shift admission."""
from copy import deepcopy

import numpy as np
import pytest

from src.agent_rl.belief import split
from src.agent_rl.utility import calibrate, control, data, flow, metrics as m


def test_both_populations_obey_a_single_feasible_cut():
    y = np.tile([False, False, True, True],2)
    new = np.repeat([True,False],4)
    x = np.array([.05,.2,.5,.6,.2,.3,.4,.7])
    r = calibrate.solve(x,y,new)
    assert r["feasible"] and r["threshold"] == .4
    assert all(group["fpr"] == group["fnr"] == 0 for group in r["support"].values())
    assert r == calibrate.solve(x[::-1],y[::-1],new[::-1])


def test_inseparable_ties_never_reported_feasible():
    y = np.tile([True,False],2)
    fresh = np.repeat([True,False],2)
    r = calibrate.solve(np.full(4,.25),y,fresh)
    assert not r["feasible"] and r["violation"] == pytest.approx(.2)
    assert r["threshold"] == .25 and r["support"]["background"]["fpr"] == 1.


def test_fpr_cap_is_active_even_when_extra_recall_is_possible():
    y = np.tile(np.repeat([True,False],100),2)
    fresh = np.repeat([True,False],200)
    x = np.tile(np.r_[np.full(9,.2), np.full(91,.6), np.full(81,.3), np.full(19,.1)],2)
    result = calibrate.solve(x,y,fresh)
    assert result["feasible"] and result["threshold"] == .6
    assert result["support"]["new"]["fnr"] == .09


@pytest.mark.parametrize("problem",["nan","overflow","support","labels","shape"])
def test_invalid_calibration(problem):
    y = np.tile([True,False],2)
    fresh = np.repeat([True,False],2)
    x = np.linspace(.1,.9,4)
    if problem == "nan":
        x[1] = np.nan
    elif problem == "overflow":
        x[1] = 2.
    elif problem == "support":
        fresh[:] = True
    elif problem == "labels":
        y = y.astype(int)
    else:
        x = x[:-1]
    with pytest.raises(ValueError):
        calibrate.solve(x,y,fresh)


def test_pre_purchase_expected_cost_matches_explicit_posterior_risks():
    rng = np.random.default_rng(51)
    law = rng.dirichlet(np.arange(1,10),size=(2,2))
    cutoff = .16
    value = flow.Value(law,cutoff)
    for p in (0.,.053,.16,.618,1.):
        marginal = p*law[:,1]+(1-p)*law[:,0]
        posterior = p*law[:,1]/marginal
        risk = lambda q: np.where(q >= cutoff,1-q,(1-cutoff)/cutoff*q)
        gain = .85*(risk(p)-(risk(posterior)*marginal).sum(1))
        np.testing.assert_allclose(value.expected(np.arange(2),np.full(2,p)),gain,atol=1e-14)


def test_information_without_a_decision_change_has_no_utility():
    law = np.ones((1,2,9))/9
    law[0,0,:2] += [.01,-.01]
    util = flow.Value(law,.5)
    assert util.gain[0,100] == pytest.approx(0)
    assert util.gain[0,500] > 0
    with pytest.raises(ValueError):
        flow.Value(law*2,.5)


def test_effective_actor_learns_from_paired_costs():
    z = flow.MYOPIC
    direction = np.ones_like(z)
    np.testing.assert_array_equal(control.update(z,direction,[[2,5],[5,2]]),z)
    assert (control.update(z,direction,[[3,4],[2,3]]) > z).all()
    with pytest.raises(ValueError):
        control.update(z,direction,[[0,np.nan],[1.,2.]])


def test_full_day_cost_penalizes_regressions_against_a_fixed_schedule():
    ref = dict(n=60,positive=20,full_n=120,full_positive=40,quota=10,queries=10,
               miss=1,full_miss=2,false_alarm=16,full_false_alarm=32,ticks=5,full_ticks=10,
               roc_tp=18.,roc_fp=15.,roc_bg_tp=18.,roc_bg_fp=15.)
    base = control.cost(ref,ref)
    for change in (dict(full_miss=4),dict(full_false_alarm=38),dict(full_ticks=12),
                   dict(miss=3,full_miss=4),dict(ticks=8,full_ticks=13)):
        assert control.cost(dict(ref,**change),ref) > base
    with pytest.raises(ValueError):
        control.cost(dict(ref,quota=9,queries=9),ref)


def test_policy_cannot_be_replaced_or_reordered():
    f = data.ROOT/"policy-slow-medium.json"
    seed = control.SEEDS[0]
    saved = data._read(f)["policies"][str(seed)]
    assert np.any(control.reconstruct(seed,saved) != 0.)
    for key in ("steps","actor"):
        r = deepcopy(saved)
        if key == "steps":
            r[key][0]["date"] = "invalid"
        else:
            r[key][0][0] += .1
        with pytest.raises(ValueError):
            control.reconstruct(seed,r)


def test_new_dates_must_follow_all_development_and_not_reuse_previous_holdout():
    data.check_dates()
    assert set(data.DAYS).isdisjoint(split.ORDER)
    assert len(set(data.DAYS)) == 8
    assert sum(data.PINS[d][1] for d in data.DAYS) == 678255229
    assert m.TARGET == .9 and m.FPR_CAP == .8


def test_same_day_pair_admission_and_anonymity(tmp_path):
    seen = {999999998}
    rows = [(i, "N24W084",7,"4"*80,"demo") for i in (999999998,999999999)]
    for mode in m.MODES:
        folder = tmp_path/mode
        folder.mkdir()
        ids, meta = data._panel(rows,data.DAYS[0],seen,folder)
        assert meta["scored"] == meta["repeats"] == 1
        assert meta["source_sha256"] == data.PINS[data.DAYS[0]][0]
        path = folder/(data.DAYS[0]+".csv")
        assert not any(str(i) in path.read_text() for i in ids)
        with pytest.raises(ValueError):
            data._panel(rows+rows,data.DAYS[0],seen,folder)
    assert seen == {999999998}


def test_blind_extraction_needs_expected_lock(tmp_path):
    with pytest.raises(ValueError, match="checksum"):
        data.prepare(tmp_path/"scratch", "0"*64, tmp_path/"public")
    assert not (tmp_path/"public").exists()
