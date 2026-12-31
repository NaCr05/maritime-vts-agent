"""Bound the published study to the chronological cohorts, models and per-day reports."""
from itertools import product

import numpy as np
import pytest

from docs.belief import breakdown, verify
from docs.preference.verify import compare
from src.agent_rl.belief import benchmark as b, data, fit, metrics as m, split
from src.agent_rl.nprank import benchmark as previous
from ui import belief_page as page


@pytest.fixture(scope="module")
def models():
    return b.read_lock()


def test_day_objects_and_cumulative_population():
    dev = data.manifest("dev")
    audit = data.manifest()
    assert len(dev["panels"]) == 22 and len(audit["panels"]) == 8
    assert dev["distinct_ids"] == audit["excluded_ids"]
    assert audit["distinct_ids"] > audit["excluded_ids"]
    assert set(b.DAYS).isdisjoint(previous.DAYS + previous.history.DAYS)
    assert sum(dev["panels"][d]["day"]["candidates"] for d in split.TRAIN) == 62121
    for z in m.MODES:
        assert {p.stem for p in (data.DATA / z).glob("*.csv")} == set(split.SHA)
    for manifest in (dev,audit):
        for r in manifest["panels"].values():
            assert min(r["coverage"]["hourly_min"]) > 0
            assert r["day"]["scored"]+r["rush"]["scored"]-r["new_overlap"] == r["new_ids"]
            assert r["day"]["candidates"]+r["rush"]["candidates"]-r["overlap"] == r["union"]


def test_every_published_policy_is_reconstructable(models):
    _,_,_,heads,actors = models
    assert len(heads) == 4 and len(actors) == 20
    for values in heads.values():
        assert len(values["adaptive"]) == 4
        assert set(values) == {"legacy","erm","dro","adaptive"}
        assert not np.allclose(values["erm"]["model"]["mass"],values["dro"]["model"]["mass"])
    for v in actors.values():
        np.testing.assert_array_equal(v["belief"][:,:-1],v["rl"][:,:-1])
        assert not v["belief"][:,-1].any()
        assert v["rl"][0,-1] > 0
        assert not v["adaptive"].any()


def test_reconstructed_report():
    totals, groups, rows = verify.verify()
    audit = data.manifest()
    for z in m.MODES:
        assert totals[z] == [sum(r[z][k] for r in audit["panels"].values())
                             for k in ("candidates","scored")]
    assert (groups,rows) == (960,6720)


def test_breakdown_and_separate_historical_check():
    compare(b.read(b.ROOT / "breakdown.json"),breakdown.evaluate())
    extra = b.read(b.ROOT/"historical.json")
    assert set(extra["dates"]) == set(previous.DAYS)
    assert extra["freeze"] == b.digest(b.ROOT/"lock.json")
    assert extra["previous_sha256"] == b.digest(previous.ROOT/"report.json")
    assert extra["source_sha256"] == b.digest(previous.ROOT/"cases/blind.json")
    assert extra["runs"] == 2520
    margins = extra["sparse_tight_adaptive"]
    for kind, total in (("positive", 2235), ("negative", 6258)):
        item = margins[kind]
        assert item["n"] == item["alarms"] == total
        assert 0 < item["immediate"] == item["immediate_alarms"] <= total
        assert 0 < item["min_margin"] <= item["median_margin"]
    for panel in extra["panels"]:
        assert set(panel["current"]) == set(m.POLICIES)
        if (panel["task"],panel["profile"]) == ("sparse","tight"):
            assert 0.097 < 1-panel["old"]["fixed_fnr"] < .099


def test_dashboard_panels_and_operating_points():
    panels, draws = page._load()
    assert draws == m.DRAWS == 10_000
    assert set(panels) == set(product(m.MODES, m.TASKS, m.PROFILES))
    for item in panels.values():
        assert item["groups"] == 120 and len(item["daily"]) == 8
        for pair in item["comparisons"]:
            actual, matched = page._scores(item,pair)
            assert len(actual) == len(m.POLICIES) == len(matched)
            assert not pair["stable"] or pair["stable_actual"]


@pytest.mark.parametrize("mode",m.MODES)
def test_replay_each_rule_from_a_real_heldout_day(mode, models):
    d,s,h = b.DAYS[0],b.SEEDS[0],b.TAPES[0]
    group = fit.panel(d,mode,models[0])
    idx = {(r["task"],r["profile"],r["policy"]):r for r in verify.records(b.ROOT)
           if (r["day"],r["mode"],r["seed"],r["tape"]) == (d,mode,s,h)}
    ledger = b.Audit()
    for r in b.evaluate(group,d,mode,models,[s],[h],ledger):
        compare(idx.pop((r["task"],r["profile"],r["policy"])),r)
    assert ledger.count == 16 and not idx


def test_routing_cells_exclude_background_and_keep_empty_strata():
    from types import SimpleNamespace
    from docs.belief.contexts import counts

    day = SimpleNamespace(arrival=np.r_[0, 0, np.ones(144, int)],
                          scored=np.arange(146) < 4, labels={"slow": np.ones(146, bool)})
    path = SimpleNamespace(stop=np.r_[0, 1, 0, 0, np.ones(142, int)])
    alarms = np.arange(146) == 2
    cells = counts(day, "slow", path, alarms)
    np.testing.assert_array_equal(cells, [[1, 1, 2, 0], [1, 1, 1, 0]])


def test_rush_routing_totals_match_both_schedulers():
    table = b.read(b.ROOT / "contexts.json")
    assert table["mode"] == "rush" and table["freeze"] == b.digest(b.ROOT / "lock.json")
    cells = {(r["task"], r["profile"], r["policy"]): r for r in table["panels"]}
    assert len(cells) == len(table["panels"]) == 8
    runs = [r for r in verify.records(b.ROOT) if r["mode"] == "rush"]
    for key in product(m.TASKS, m.PROFILES, ("adaptive", "rl")):
        part = [r for r in runs if (r["task"], r["profile"], r["policy"]) == key]
        v = cells[key]
        assert len(v["positives"]) == len(v["misses"]) == 4
        assert all(0 <= x <= n for x, n in zip(v["misses"], v["positives"], strict=True))
        for column, field, early in (("positives", "positive", "immediate_pos"),
                                     ("misses", "miss", "immediate_miss")):
            assert sum(v[column]) == sum(r[field] for r in part)
            assert sum(v[column][::2]) == sum(r[early] for r in part)


def test_predecode_protocol_and_reporting_correction():
    original = b.ROOT / "lock-predecode.json"
    assert b.digest(original) == "b1a12a313f5942c39415fe5a0b41b2210dce4735d597c684184aeceeefa2fa7a"
    before, after = b.read(original), b.read(b.ROOT / "lock.json")
    source = "belief/metrics.py"
    assert before["sources"][source] != after["sources"][source]
    before["sources"][source] = b.digest(m.__file__)
    assert before == after
