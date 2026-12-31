"""Causal replay of the dual temporal models without the training framework."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.agent_rl.traffic import data, prior
from src.agent_rl.utility import temporal


@pytest.fixture(scope="module")
def params():
    path = Path(__file__).resolve().parents[1] / "docs/utility/temporal.json"
    return json.loads(path.read_text(encoding="utf8"))


def sample(params):
    return [data.Record(f"c20260105{i:04}", grid, 72-i,
                        "3"*10 + "1"*10 + "."*10 + "4"*10 + "2"*10 + "0"*30, i%2 == 0)
            for i, grid in enumerate(params["grids"][:5])][::-1]


def test_frozen_training_and_inference_agreement(params):
    assert params["signature"] == temporal.sources()
    assert params["n"] == 62121 + 24245
    assert len(params["signature"]["inputs"]) == 22
    assert params["grids"] == sorted(set(params["grids"]))
    for arm in ("plain", "zone"):
        model = params[arm]
        assert model["max_logit_error"] <= 1e-10
        assert len(model["bce"]) == temporal.EPOCHS
        assert model["bce"][0] > model["bce"][-1] > 0
        assert not any(model["weights"]["grid.weight"][0])
        assert np.count_nonzero(model["weights"]["qkv.weight"]) > 0


@pytest.mark.parametrize("zone", [False, True])
def test_every_tick_is_independent_of_future_messages(params, zone):
    rows = sample(params)
    expected = temporal.predict(rows, prior.prepare(rows), params, zone=zone)
    assert expected.shape == (len(rows), 6, 2)
    assert np.all((expected > 0) & (expected < 1))
    for tick in range(6):
        end = (tick+1)*10
        modified = [replace(r, minutes=r.minutes[:end] + "3"*(80-end)) for r in rows]
        actual = temporal.predict(modified, prior.prepare(modified), params, zone=zone)
        np.testing.assert_array_equal(actual[:, :tick+1], expected[:, :tick+1])
        if tick < 5:
            assert not np.array_equal(actual[:, tick+1:], expected[:, tick+1:])


@pytest.mark.parametrize("zone", [False, True])
def test_only_public_clock_bulletins_and_optional_admission_grid(params, zone):
    rows = sample(params)
    day = prior.prepare(rows)
    ordinary = temporal.predict(rows, day, params, zone=zone)
    # No paid channel, day labels, anonymous scoring mask or raw records available.
    public = SimpleNamespace(arrival=day.arrival, observed=day.observed)
    admission = [SimpleNamespace(case_id=r.case_id, zone=r.zone, arrival=r.arrival)
                 for r in reversed(rows)]
    result = temporal.predict(admission, public, params, zone=zone)
    np.testing.assert_array_equal(result, ordinary)
    # Changing the raw signal without changing the coarse public message is invisible.
    changed = [replace(r, minutes="...3......" + r.minutes[10:60] + "."*20,
                       scored=not r.scored) for r in rows]
    alternative = prior.prepare(changed)
    assert np.any(day.detail != alternative.detail)
    np.testing.assert_array_equal(temporal.predict(changed, alternative, params, zone=zone),
                                  ordinary)


def test_location_intervention_and_out_of_vocabulary_grid(params):
    rows = sample(params)
    day = prior.prepare(rows)
    unknown = [replace(r, zone="OTHER") for r in rows]
    assert not np.array_equal(temporal.predict(rows, day, params),
                              temporal.predict(unknown, day, params))
    np.testing.assert_array_equal(temporal.predict(rows, day, params, zone=False),
                                  temporal.predict(unknown, day, params, zone=False))
    with pytest.raises(ValueError, match="warm-up grid"):
        temporal.predict(rows[:-1], day, params)
