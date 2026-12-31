"""Leave-one-out coverage, actor masking and signed dual-price updates."""
from dataclasses import replace

import numpy as np
import pytest

from src.agent_rl.spatial import context, control as ctl, calibrate as c


def example():
    # Rows sorted by identity and time. Ship 3 is in another cell.
    return [np.array(v) for v in ([1,1,2,2,2,3,4,5], [3,4,3,4,5,4,3,4],
             [33,33,33,33,33,39,33,33], [-76]*8, [2,8,6,7,9,8,3,2])]


def test_exclude_self_and_measure_peer_loss():
    data = example()
    a = context.scale(*data,np.array([1]),4)
    # Current peers 2 and 5 report 9 minutes combined, previous peers 2 and 4.
    np.testing.assert_allclose(a,[[np.log(3)/6,.45,np.log(3)/6,.25]])
    data[-1][[0,1,4,5]] = 10
    np.testing.assert_array_equal(context.scale(*data,np.array([1]),4),a)
    data[-1][3] = 6
    assert context.scale(*data,np.array([1]),4)[0,1] == .4


def test_no_neighbours_no_own_signal():
    values = [x[:2] for x in example()]
    assert not context.scale(*values,np.array([1]),1).any()


def test_adjacent_cell_only_enters_large_scale():
    values = example()
    values[2] = values[2].astype(float)
    values[2][3] += .5
    assert context.scale(*values,np.array([1]),4)[0,1] == .2
    assert context.scale(*values,np.array([1]),1)[0,1] == .45


def test_aligned_quantized_context():
    rows = c.data.load(c.split.TRAIN[0])
    day = c.c.traffic.prepare(rows)
    x = context.features(rows[::-1],day)
    assert x.shape == (len(rows),8) and 0 <= x.min() <= x.max() <= 1
    with pytest.raises(ValueError,match="Unaligned"):
        context.features(rows,replace(day,arrival=day.arrival+1))


@pytest.mark.parametrize("seed",ctl.SEEDS)
def test_ablations_share_directions_only_in_enabled_heads(seed):
    q,w,b = [list(ctl.trials(seed,a)) for a in ctl.ARMS]
    for x,y,z in zip(q,w,b,strict=True):
        assert x[:2] == y[:2] == z[:2]
        np.testing.assert_array_equal(x[2]+y[2],z[2])
        assert not x[2][1].any() and not y[2][0].any()


def test_prices_and_task_priorities():
    ref = np.array([.08,.7,.4,.09,.69,.45])
    bad = np.array([.12,.91,.5,.15,.93,.5])
    a,prices = ctl.advance("sparse",ctl.flow.MYOPIC,ctl.INITIAL,np.ones((2,8)),ref,np.stack([bad,bad]))
    assert (prices > ctl.INITIAL).all() and not a.any()
    good = ref*.6
    _,lower = ctl.advance("slow",a,prices,np.ones((2,8)),ref,np.stack([good,good]))
    assert (lower < prices).all() and lower.min() >= 0
    pair = np.stack([good,good])
    pair[1,1] += .01
    pair[1,2] -= .03
    x,y = [ctl.advance(t,a,prices,np.ones((2,8)),ref,pair)[0] for t in ("slow","sparse")]
    assert (x > 0).all() and (y < 0).all()


def test_prices_bound_and_invalid_reward():
    ref = np.ones(6)
    d = np.ones((2,8))
    pair = np.ones((2,6))
    _,z = ctl.advance("slow",ctl.flow.MYOPIC,np.full(8,20.),d,ref,pair)
    assert z.max() == 20
    pair[0,0] = np.nan
    with pytest.raises(ValueError):
        ctl.advance("slow",ctl.flow.MYOPIC,ctl.INITIAL,d,ref,pair)


def test_full_day_cost_uses_background_counts():
    row = dict(n=20,full_n=100,positive=5,full_positive=25,queries=8,quota=8,miss=1,
               full_miss=3,false_alarm=3,full_false_alarm=33,ticks=20,full_ticks=120)
    np.testing.assert_allclose(ctl.outcomes(row),[.2,.2,.2,.1,.5,.25])
    with pytest.raises(ValueError):
        ctl.outcomes(dict(row,queries=9))
