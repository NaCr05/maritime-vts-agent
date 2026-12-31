"""Fail closed on amended splits, inconsistent coverage and corrupted schedules."""

import numpy as np
import pytest

from src.agent_rl.event import benchmark as b, control, data, metrics as m


def coverage(n):
    hourly = [max(60-n,0)] + [60]*23
    return dict(missing=list(range(n)), hourly_vessel_minutes=hourly, hourly_min=[0]+[1]*23,
                vessel_minutes=sum(hourly), rows=1500)


def test_gap_threshold_and_corruption():
    data.source.check_coverage(coverage(30))
    with pytest.raises(ValueError):
        data.require_gap(coverage(30))
    for n in (31,60):
        row = coverage(n)
        data.require_gap(row)
        with pytest.raises(data.source.CoverageError):
            data.source.check_coverage(row)
        with pytest.raises(ValueError):
            data.require_gap(dict(row,vessel_minutes=0))


def test_decode_requires_freeze_before_raw_io(monkeypatch,tmp_path):
    monkeypatch.setattr(data,"DATA",tmp_path/"absent")
    monkeypatch.setattr(data,"stamp",lambda:dict(frozen="correct"))
    monkeypatch.setattr(b,"check_lock",lambda:pytest.fail("Passed the wrong lock"))
    with pytest.raises(ValueError,match="Wrong lock"):
        data.prepare(tmp_path,"changed")


def test_duplicate_source_pin_rejected(monkeypatch):
    data.check_dates()
    monkeypatch.setitem(data.PINS,data.PLANNED[1],data.PINS[data.PLANNED[0]])
    with pytest.raises(ValueError,match="duplicate"):
        data.check_dates()


def test_every_mask_reuses_date_order_and_failures():
    dates = data.source.LEARN
    for seed in b.SEEDS:
        sets = [list(control.trials(seed,a,dates)) for a in control.ARMS]
        for steps in zip(*sets,strict=True):
            assert len({(v[0],tuple(v[1])) for v in steps}) == 1
            signs = steps[-1][2]
            for i,mask in enumerate(control.MASK.values()):
                assert np.array_equal(steps[i][2],signs*np.array(mask)[None,:,None])


def test_antithetic_updates_use_elapsed_cost_and_move_only_trained_heads():
    ref = np.array([.05,.5,.20,.03,.5,.20])
    outcomes = np.tile(ref,(control.DIRECTIONS,2,1))
    outcomes[:,1,2] -= .01
    actor = control.flow.MYOPIC
    direction = np.zeros((control.DIRECTIONS,3,8))
    direction[:,2] = 1
    updated,prices = control.advance("sparse",actor,control.search.INITIAL,direction,ref,outcomes)
    assert (updated[2] > 0).all() and not updated[:2].any()
    assert prices[0] < control.search.INITIAL[0]
    with pytest.raises(ValueError,match="daily return"):
        control.advance("sparse",actor,prices,direction,ref,outcomes*np.nan)


def test_ledger_rejects_free_time_and_spurious_updates():
    row = dict(policy="static", full_n=5,full_ticks=5,visits=7,hold1=0,hold2=1,hold3=1,
               interrupts=0,released=0,slept=3,cut_updates=0,infeasible_flags=0,cut_sum=50101)
    m.activity(row)
    for k in ("visits","full_ticks","hold2","slept","released","cut_updates","interrupts"):
        with pytest.raises(ValueError,match="ledger"):
            m.activity(dict(row,**{k:row[k]+1}))


def test_source_bytes_validated_before_any_parser(monkeypatch,tmp_path):
    from base64 import b64encode
    from hashlib import md5, sha256
    from docs.event.download import fetch
    day = data.PLANNED[0]
    path = tmp_path/f"ais-{day}.csv.zst"
    raw = b"compressed"
    monkeypatch.setitem(data.PINS,day,[len(raw),b64encode(md5(raw,usedforsecurity=False).digest()).decode(),"tag"])
    monkeypatch.setattr(data.source,"read_day",lambda *_:pytest.fail("Parsed wrong bytes"))
    path.write_bytes(raw)
    assert fetch(day,tmp_path) == sha256(raw).hexdigest()
    path.write_bytes(raw[::-1])
    with pytest.raises(ValueError,match="Unexpected NOAA"):
        data._decode((path,day))


def test_json_activity_preserves_numpy_integers_and_rejects_fractions():
    import json
    row = dict(policy="rl",denied=np.int64(8),information=.125)
    saved = json.loads(json.dumps(m._counts([row,row])))
    assert saved["rl"] == dict(denied=16,information=.25)
    with pytest.raises(TypeError):
        m._counts([dict(row,denied=1.5)])
