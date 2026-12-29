"""Verify every frozen choice and reconstruct held-out two-population evidence."""
import json
from itertools import product

import numpy as np
import pytest

from docs.recurrent import contrasts, forecast, verify
from docs.traffic.verify import check_path, records
from src.agent_rl.recurrent import benchmark as b, data, env, train
from ui import recurrent_page


def test_chronology_masks_and_models():
    shared, tables, actors = b.read_lock()
    assert len(shared["losses"]) == 12 and shared["losses"][-1] < shared["losses"][0]
    assert set(tables) == set(b.TASKS) and len(actors) == 20
    assert len(b.SEEDS) == 5 and len(b.TAPES) == 3 and b.DRAWS == 10000
    assert set(data.DAYS).isdisjoint(data.HISTORY) and len(data.DAYS) == 7
    assert sorted(data.DAYS) == list(data.DAYS)
    assert {f.stem for f in data.DATA.glob("*.csv")} == set(data.DAYS)
    assert sum(r.scored for day in data.TRAIN for r in data.load(day)) == 14399
    for key, fallback in verify.guard_map().items():
        assert actors[key]["guard"] is actors[key][fallback]
        assert set(train.POLICIES) <= actors[key].keys()


def test_published_duals_and_negative_controls():
    for task, p, seed in product(b.TASKS, env.PROFILES, b.SEEDS):
        entries = data._read(b.ROOT / "weights" / f"{task}-{p}-{seed}.json")
        assert all(len(e["steps"]) == 12 for e in entries.values())
        assert all(not any(step["prices"]) for step in entries["rec_ac"]["steps"])
        assert any(any(step["prices"]) for step in entries["rec_dual"]["steps"])
        soft = data._read(b.ROOT / "weights" / f"{task}-{p}.json")
        target = soft["candidates"][soft["choice"]]
        entries["rec_dual"]["steps"][-1]["prices"][0] += 1.
        with pytest.raises(ValueError, match="multiplier"):
            b.restore(entries["rec_dual"], "rec_dual", target, seed)


def test_rebuild_paired_results():
    audit = data._read(data.DATA / "blind.json")
    assert audit["excluded_ids"] == 26181
    n, k, count, runs, _ = verify.verify()
    assert n == sum(r["candidates"] for r in audit["panels"].values())
    assert k == audit["distinct_ids"] - audit["excluded_ids"] and 0 < k < n
    assert (count, runs) == (420, 2940)


def test_dashboard_and_prediction_diagnostics():
    panels, draws = recurrent_page._load()
    assert draws == b.DRAWS and len(panels) == 4
    for p in panels.values():
        assert p["groups"] == 105 and set(p["summary"]) == set(train.POLICIES)
        assert len(recurrent_page._scores(p, "rec_soft")) == 3
        assert len(recurrent_page._criteria(p, p["paired"]["rec_soft"])) == 4
    actual = json.loads((b.ROOT / "forecast.json").read_text(encoding="utf-8"))
    verify.compare(actual, forecast.evaluate())


def test_policy_fallback_and_supervised_comparisons():
    actual = data._read(b.ROOT / "contrasts.json")
    verify.compare(actual, contrasts.evaluate())


def test_heldout_schedule_and_mask_invariance():
    model, tables, actors = b.read_lock()
    d, seed, tape = data.DAYS[0], b.SEEDS[0], b.TAPES[0]
    panel = b.prepare([d], model, b.ROOT)[0]
    task, p = "sparse", "medium"
    key = [int(d.replace("-", "")), tape]
    weights = actors[task, p, seed]["rec_dual"]
    row, trace = env.rollout(panel, task, p, key, tables[task], weights, trace=True)
    check_path(panel.day, task, p, key, row, trace)
    original = next(r for r in records(b.ROOT) if (
        r["task"], r["profile"], r["seed"], r["tape"], r["day"], r["policy"]
    ) == (task, p, seed, tape, d, "rec_dual"))
    verify.compare({k: original[k] for k in row}, row)
    np.logical_not(panel.day.scored, out=panel.day.scored)
    other, path = env.rollout(panel, task, p, key, tables[task], weights, trace=True)
    assert path.ledger == trace.ledger
    assert other["miss"] + row["miss"] == row["full_miss"]
