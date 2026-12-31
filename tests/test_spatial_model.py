"""Synthetic visibility tests for time-aligned, leave-one-out spatial attention."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from src.agent_rl.spatial import model
from src.agent_rl.traffic import data, prior


@pytest.fixture(scope="module")
def params():
    path = Path(__file__).resolve().parents[1] / "docs/spatial/model.json"
    return json.loads(path.read_text(encoding="utf-8"))


def case(i, zone="N36W076", arrival=10, minutes="3"*80):
    return data.Record(f"c20260105{i:04}", zone, arrival, minutes, False)


def cells(records):
    day = prior.prepare(records)
    return model.peer_cells(model.temporal._zones(records, day), day.arrival,
                            model.encoder.ship_inputs(day))


def score(records, params, **kwargs):
    day = prior.prepare(records)
    # No paid details, scores, queue membership or labels are available.
    public = replace(day, detail=None, labels=None, scored=None, batches=None)
    return model.predict(records, public, params, **kwargs)


def test_frozen_models_only_use_the_eleven_staggered_training_days(params):
    assert params["signature"] == model.sources()
    assert params["n"] == 62121
    assert len(params["signature"]["inputs"]) == 11
    assert set(params["signature"]["coverage"]) == set(model.split.TRAIN)
    assert params["grids"] == sorted(set(params["grids"]))
    for name in ("temporal", "peer", "full"):
        fitted = params[name]
        assert len(fitted["bce"]) == model.EPOCHS
        assert 0 < fitted["bce"][-1] < fitted["bce"][0]
        assert fitted["max_logit_error"] < 1e-10
        assert not np.any(fitted["weights"]["grid.weight"][0])


def test_neighborhood_excludes_self_and_is_indexed_in_utc():
    assert not np.any(cells([case(1)]))
    records = [case(1), case(2, arrival=12, minutes="2"*10 + "."*10 + "3"*60),
               case(3, "N40W076", arrival=9), case(4, "N40W080")]
    p = cells(records[::-1])
    assert not np.any(p[0, :2, 0])
    np.testing.assert_allclose(p[0, 2, 0, 1:8], [0,1,0,0,0,1,0])
    np.testing.assert_allclose(p[0, 3, 0, 1:8], [1,0,0,1,0,0,.2])
    np.testing.assert_allclose(p[0, 4, 0, 1:8], [0,0,1,0,1,0,.4])
    assert p[0, 0, 1, 7] == .2 and p[0, 4, 1, 7] == 1
    assert not np.any(p[0, 5, 1])
    assert not np.any(p[0, :, 2:])
    # A focal vessel's own signal cannot be fed back through its cell average.
    np.testing.assert_array_equal(p[0], cells([case(1, minutes="0"*80), *records[1:]])[0])


def test_spatial_information_flows_only_after_peer_arrival(params):
    records = [case(1), case(2, arrival=13)]
    changed = [case(1), case(2, arrival=13, minutes="2"*80)]
    s, t = score(records,params), score(changed,params)
    np.testing.assert_allclose(s[0, :3], t[0, :3], atol=1e-12, rtol=0)
    assert np.max(abs(s[0, 3:] - t[0, 3:])) > 1e-7
    np.testing.assert_array_equal(score(records,params,spatial=False)[0],
                                  score(changed,params,spatial=False)[0])
    np.testing.assert_array_equal(score(records,params), score(records[::-1],params))


def test_attention_mask_hides_empty_and_distant_cells(params):
    records = [case(1), case(2, "N32W084")]
    alone = score(records[:1],params)[0]
    assert np.all((alone > 0) & (alone < 1))
    np.testing.assert_allclose(score(records,params)[0], alone, atol=1e-12, rtol=0)
    # An isolated ship has exactly the zero peer correction.
    d = prior.prepare(records[:1])
    ids = model.temporal._indices(params["grids"], [records[0].zone])
    x = model.encoder.ship_inputs(d)
    w = params["peer"]["weights"]
    np.testing.assert_array_equal(model._logits(x,ids,cells(records[:1]),None,w),
                                  model._logits(x,ids,None,None,w))


@pytest.mark.parametrize("arm", ["temporal", "peer", "full"])
def test_no_private_evidence_or_future_outcomes_in_forecasts(params,arm):
    records = [case(1), case(2)]
    kwargs = dict(spatial=arm != "temporal", local=np.zeros((2,8)) if arm == "full" else None)
    forecasts = score(records, params, **kwargs)
    # Same bulletin with different paid detail, membership and future label.
    other = [replace(r,scored=True,minutes=("4"+"."*9)*6 + "0"*20) for r in records]
    np.testing.assert_array_equal(forecasts, score(other, params, **kwargs))
    for age in range(1,6):
        altered = [replace(r,minutes="3"*(age*10)+"."*(80-age*10)) for r in records]
        np.testing.assert_allclose(forecasts[:, :age], score(altered, params, **kwargs)[:, :age],
                                   atol=1e-12, rtol=0)


def test_full_uses_own_public_descriptor_and_checks_alignment(params):
    records = [case(1),case(2)]
    f = np.zeros((2,8))
    a = score(records,params,local=f)
    f[0] = 1
    b = score(records,params,local=f)
    assert np.max(abs(a[0] - b[0])) > 1e-7
    np.testing.assert_array_equal(a[1], b[1])
    with pytest.raises(ValueError):
        score(records,params,spatial=False,local=f)
    for x in (f[:1], f[:, :7], np.full_like(f,np.nan)):
        with pytest.raises(ValueError):
            score(records,params,local=x)
    with pytest.raises(ValueError):
        model.predict([case(1),case(2,arrival=20)],prior.prepare(records),params)


def test_unseen_cells_share_zero_embedding_but_keep_physical_adjacency(params):
    records = [case(1,"N80W012"), case(2,"N80W016")]
    assert not np.any(model.temporal._indices(params["grids"], [r.zone for r in records]))
    far = [records[0], replace(records[1], zone="N80W020")]
    np.testing.assert_array_equal(score(records, params, spatial=False),
                                  score(far, params, spatial=False))
    assert np.max(abs(score(records,params)[0] - score(far,params)[0])) > 1e-7
