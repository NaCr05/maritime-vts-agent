"""Cross-check the published full-traffic evidence offline."""
import numpy as np
import pytest

from docs.traffic import verify
from src.agent_rl.traffic import benchmark as b, data, env, train
from ui import traffic_page


def test_complete_protocol_and_published_choices():
    tables, actors = b.read_lock()
    assert set(tables) == set(b.TASKS) and len(actors) == 20
    assert len(data.DAYS) == 6 and len(data.TRAIN) == 6 and len(data.VALID) == 2
    assert (len(train.SEEDS), len(train.TAPES), b.DRAWS) == (5, 3, 10000)
    assert {d.stem for d in data.DATA.glob("*.csv")} == set(data.DEV + data.DAYS)
    assert len({r.case_id for d in data.DEV for r in data.load(d)}) == 45235
    for model in actors.values():
        assert set(model) == set(train.POLICIES)
        for name in ("myopic", "actor_critic"):
            diff = model[name] - model["soft"]
            assert np.all(np.any(diff != 0, axis=1)) and np.abs(diff).max() <= .600001


def test_traffic_reports_rebuild_from_raw_totals():
    n, k, runs = verify.verify()
    audit = data._read(data.DATA / "blind.json")
    assert n == sum(audit["panels"][d]["candidates"] for d in data.DAYS)
    assert 0 < k < n and k == audit["distinct_ids"] - data._read(data.DATA / "dev.json")["distinct_ids"]
    assert runs == 1440


def test_real_path_independent_ledger_and_damage():
    tables, actors = b.read_lock()
    d = data.DAYS[0]
    sample = b.panels([d], b.ROOT)[0]
    task, profile = "slow", "medium"
    tape = [int(d.replace("-", "")), train.TAPES[0]]
    weights = actors[task, profile, train.SEEDS[0]]["actor_critic"]
    row, trace = env.rollout(sample, task, profile, tape, tables[task], weights, trace=True)
    verify.check_path(sample, task, profile, tape, row, trace)
    expected = next(r for r in verify.records()
                    if (r["task"], r["profile"], r["day"], r["seed"], r["tape"], r["policy"])
                    == (task, profile, d, train.SEEDS[0], train.TAPES[0], "actor_critic"))
    verify.compare({k: expected[k] for k in row}, row)
    trace.charges[-1] += .001
    with pytest.raises(AssertionError):
        verify.check_path(sample, task, profile, tape, row, trace)


def test_report_and_dashboard_coverage():
    panels, draws = traffic_page._load()
    assert draws == b.DRAWS and len(panels) == 4
    for p in panels.values():
        assert p["groups"] == 90 and len(traffic_page._comparisons(p)) == 3
        assert set(p["summary"]) == set(train.POLICIES)
        assert len(traffic_page._scores(p, "soft")) == 2
