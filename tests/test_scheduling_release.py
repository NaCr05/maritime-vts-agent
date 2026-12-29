"""Check the published operating points and blinded schedule release."""
from itertools import product

import numpy as np

from docs.preference.verify import compare
from docs.scheduling import breakdown, verify
from src.agent_rl.scheduling import benchmark as b, data, env, metrics, train as t
from ui import scheduling_page as page


def test_independent_split_and_coverage():
    assert len(data.GATE) == 7 and len(data.DAYS) == 10
    assert sorted(set(data.GATE + data.DAYS)) == list(data.GATE + data.DAYS)
    assert {d[:7] for d in data.DAYS} == {"2026-03", "2026-04", "2026-05"}
    assert {p.stem for p in data.DATA.glob("*.csv")} == set(data.SHA)
    gate, audit = data.manifest(stage="gate"), data.manifest()
    assert gate["excluded_ids"] == 17733 and audit["excluded_ids"] == gate["distinct_ids"] == 23427
    assert not set(data.DAYS) & set(b.old.data.HISTORY + b.old.data.DAYS)


def test_shared_calibration_and_fallback():
    _, _, models, threshold, selected = b.read_lock()
    assert len(selected) == 20 and len(threshold) == 4
    for key, ready in selected.items():
        assert models[key]["safe"] is models[key]["robust" if ready else "supervised"]
        for policy in t.POLICIES:
            assert models[key][policy][0].shape[0] == 2
        assert not np.shares_memory(models[key]["mean"][0], models[key]["robust"][0])


def test_tail_comparison_and_training_pairs():
    for task, p, s in product(t.TASKS, t.PROFILES, t.SEEDS):
        file = b.ROOT / "weights" / f"{task}-{p}-{s}.json"
        models = data._read(file)["models"]
        assert len(models["robust"]["steps"]) == 9
        assert models["robust"]["steps"][0]["costs"] == models["mean"]["steps"][0]["costs"]
        for steps in zip(*(models[a]["steps"] for a in t.LEARNED), strict=True):
            assert len({tuple(r["pair"]) for r in steps}) == 1
            assert np.allclose(steps[0]["weights"], 1/3)
            assert len(steps[2]["costs"]) == 3


def test_reconstructed_counts_and_intervals():
    n, k, groups, count, _ = verify.verify()
    audit = data.manifest()
    assert n == sum(r["candidates"] for r in audit["panels"].values())
    assert k == audit["distinct_ids"] - audit["excluded_ids"]
    assert 0 < k < n and (groups, count) == (600, 4200)


def test_published_sensitivity():
    compare(data._read(b.ROOT / "breakdown.json"), breakdown.evaluate())


def test_all_dashboard_panels():
    panels, draws = page._load()
    assert len(panels) == 4 and draws == metrics.DRAWS == 10_000
    for p in panels.values():
        assert p["groups"] == 150 and set(p["summary"]) == set(t.POLICIES)
        for pair in p["comparisons"]:
            matched, fixed = page._scores(p, pair)
            assert matched and fixed


def test_blind_path_has_frozen_alarms():
    shared, tables, params, cuts, _ = b.read_lock()
    d = data.DAYS[0]
    panel = b.prepare(d, shared)
    task, p, s, h = "sparse", "medium", t.SEEDS[0], t.TAPES[0]
    tape = [int(d.replace("-", "")), h]
    cutoff = cuts[task, p]
    row, path = env.rollout(panel, task, p, tape, tables[task], params[task, p, s]["robust"],
                             cutoff, trace=True)
    verify.Ledger()(panel, task, p, tape, cutoff, row, path)
    recorded = next(r for r in verify.records(b.ROOT) if (
        r["task"], r["profile"], r["seed"], r["tape"], r["day"], r["policy"]
    ) == (task, p, s, h, d, "robust"))
    compare({k: recorded[k] for k in row}, row)
