"""End-to-end checks for the frozen NP readout and counterfactual study."""
from itertools import product

import numpy as np
import pytest
from scipy.stats import binom

from docs.nprank import breakdown, calibration, shift, thresholds, verify
from docs.preference.verify import compare
from src.agent_rl.nprank import benchmark as b, data, metrics as m, rank
from ui import nprank_page as page


@pytest.fixture(scope="module")
def study():
    return b.read_lock()


def test_calibration_boundary_is_stable_at_machine_precision():
    tied = np.array([.3, np.nextafter(.3, 1.), .4, .3 + 1e-9, .29])
    assert set(calibration.top(tied, 3)) == {0, 2, 3}
    assert set(calibration.top(tied, 2)) == {2, 3}
    assert not len(calibration.top(tied, 0))
    with pytest.raises(ValueError):
        calibration.top(tied, 6)


def test_new_dates_and_history():
    audit = data.manifest()
    assert audit["excluded_ids"] == 31618
    assert set(audit["panels"]) == {f.stem for f in data.DATA.glob("*.csv")} == set(b.DAYS)
    assert {d[:7] for d in b.DAYS} == {"2026-07", "2026-08", "2026-09"}
    assert len(b.DAYS) == 6 and len(b.history.DAYS) == 25
    assert max(b.history.DAYS) < min(b.DAYS)
    for p in audit["panels"].values():
        assert p["repeats"] > 0 and p["scored"] > 0
        assert p["coverage"]["late_rate"] <= .02 and p["coverage"]["changed_rate"] <= .02


def test_calibrated_order_statistics(study):
    models, _ = study
    assert len(models[4]) == 4
    for arms in models[4].values():
        assert set(arms) == {"ce", "np"}
        for item in arms.values():
            rule = item["rule"]
            assert len(item["model"]["losses"]) == rank.EPOCHS
            assert rule["threshold"] == min(x["cutoff"] for x in rule["limits"].values())
            for limit in rule["limits"].values():
                n, k = limit["n"], limit["index"]
                assert binom.cdf(k-1, n, rank.ALPHA) <= rank.DELTA < binom.cdf(k, n, rank.ALPHA)


def test_every_intervention_uses_the_intended_head(study):
    models, choices = study
    assert len(choices) == 20
    assert len(b.prev.read_rows(b.ROOT / "validation.csv")) == 560
    for key, accepted in choices.items():
        params = models[2][key]
        assert params["guard"] is params["joint" if accepted else "np"]
        for action, i in (("query", 0), ("stop", 1)):
            weights, memory = params[action]
            assert np.array_equal(weights[i], params["joint"][0][i])
            assert np.array_equal(weights[1-i], params["np"][0][1-i])
            assert np.array_equal(memory, params["joint"][1])
        task, p, seed = key
        fit = b.read(b.ROOT / "weights" / f"{task}-{p}-{seed}.json")
        assert len(fit["steps"]) == 12 and all(len(step["losses"]) == 4 for step in fit["steps"])


def test_reconstructed_counts_and_intervals():
    n, k, groups, count = verify.verify()
    audit = data.manifest()
    assert n == sum(r["candidates"] for r in audit["panels"].values())
    assert k == audit["distinct_ids"] - audit["excluded_ids"]
    assert 0 < k < n and (groups, count) == (360, 2880)


def test_published_breakdown():
    result = breakdown.evaluate()
    compare(b.read(b.ROOT / "breakdown.json"), result)
    effects = result["decomposition"]
    for f in m.FIELDS:
        np.testing.assert_allclose(effects["query"]["delta"][f] + effects["stop"]["delta"][f],
                                   effects["joint"]["delta"][f], atol=1e-10)


def test_threshold_sensitivity(study):
    # One miss is allowed in each group of ten, with an inclusive boundary.
    x = np.arange(20) / 20
    y = np.ones(20, dtype=bool)
    assert thresholds.empirical(x, y, x < .5) == .05
    limits = thresholds.thresholds(study[0])
    compare(b.read(b.ROOT / "shift.json"), shift.evaluate())
    result = b.read(b.ROOT / "thresholds.json")
    assert len(result["runs"]) == 288 and len(result["summary"]) == 16
    published = b.read(b.ROOT / "report.json")["panels"]
    for s in result["summary"]:
        rows = [r for r in result["runs"] if all(
            r[k] == s[k] for k in ("task", "profile", "arm", "method"))]
        key = s["task"], s["profile"], s["arm"]
        assert len(rows) == 18
        assert all(r["threshold"] == limits[key][s["method"]] for r in rows)
        values = thresholds.rates(rows)
        compare({k: s[k] for k in values}, values)
        if s["method"] == "np":
            p = next(p for p in published if (p["task"], p["profile"]) == key[:2])
            v = p["summary"][key[2]]
            compare(values, dict(recall=1-v["fixed_fnr"], fpr=v["fixed_fpr"],
                                 bg_recall=1-v["fixed_bg_fnr"], bg_fpr=v["fixed_bg_fpr"]))


def test_dashboard_release():
    panels, draws = page._load()
    assert set(panels) == set(product(b.TASKS, b.PROFILES))
    assert draws == m.DRAWS == 10_000
    for p in panels.values():
        assert p["groups"] == 90 and set(p["summary"]) == set(m.POLICIES)
        assert page._effects(p)
        for pair in p["comparisons"]:
            matched, fixed = page._scores(p, pair)
            assert len(matched) == len(fixed) == len(m.POLICIES)


def test_replay_all_interventions_on_shared_faults(study):
    models, _ = study
    day, seed, tape = b.DAYS[0], b.SEEDS[0], b.TAPES[0]
    group = b.prepare(day, models[0])
    ledger = verify.Ledger()
    keys = ("task", "profile", "policy")
    saved = {tuple(r[k] for k in keys): r for r in verify.records(b.ROOT)
             if (r["day"], r["seed"], r["tape"]) == (day, seed, tape)}
    for row in b.evaluate(group, day, models, [seed], [tape], audit=ledger):
        compare(saved.pop(tuple(row[k] for k in keys)), row)
    assert not saved
    assert ledger.count == 20 and ledger.scores == 24
