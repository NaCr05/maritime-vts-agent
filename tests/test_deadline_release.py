"""Check the published deadline lock, AIS panels, paired scores and gain probes."""
import csv
from itertools import product
import json
from math import isfinite

import numpy as np

from docs.deadline import verify
from src.agent_rl.cvar.objective import Prices
from src.agent_rl.deadline import benchmark as b, data, metrics, train
from src.agent_rl.stream.env import target
from ui import deadline_page as page


def read(name):
    with (b.ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_early_alert_diagnostic_conditions_on_common_detections():
    # Shared hits improve by two ticks. A lost hit and a newly detected hit
    # count towards recall, and neither shifts the matched timing estimate.
    cube = np.zeros((len(verify.POLICIES), 1, 4, 5), dtype=int)
    cube[verify.MISS_REF, 0, :, 1:3] = [(1, 5), (1, 3), (0, 2), (1, 0)]
    cube[-1, 0, :, 1:3] = [(1, 3), (0, 4), (1, 5), (1, 5)]
    counts = verify.matched_alerts(cube, np.array([True, True, True, False]))
    assert dict(counts["task_cvar"]) == dict(positives=3, both=1, earlier=1, later=0,
                                            saved_minutes=20, control_by_40=1, full_by_40=1,
                                            recovered=1, lost=1)


def test_locked_sources_and_validation_selection():
    spec = json.loads((b.ROOT / "lock.json").read_text(encoding="utf-8"))
    fits = spec.pop("fits")
    assert spec == b.protocol(b.ROOT)
    assert spec["draws"] == 10000
    assert max(train.TRAIN) < train.CALIBRATE < min(train.VALID)
    assert max(train.VALID) < min(data.DAYS)
    assert set(train.TAPES).isdisjoint(b.TAPES)
    assert [(s["task"], s["seed"]) for s in fits] == list(product(b.TASKS, b.SEEDS))
    for stamp in fits:
        task, history = stamp["task"], stamp["history"]
        assert set(stamp["selected"]) == set(stamp["models"]) == set(train.PROFILES)
        for candidate, args in zip(history, train.MENU[task], strict=True):
            assert Prices(**candidate["prices"]) == Prices(*args)
            assert len(candidate["digest"]) == 64
            assert set(candidate["scores"]) == set(train.PROFILES)
        for profile in train.PROFILES:
            ref = stamp["reference"][profile]
            ranks = [train.rank(r["scores"][profile], ref, task) for r in history]
            selected = min(range(len(history)), key=ranks.__getitem__)
            assert selected == stamp["selected"][profile]
            models = stamp["models"][profile]
            assert set(models) == {"deadline", "flat_time", "one_stage"}
            assert all(len(value) == 64 for value in models.values())
            assert models[metrics.FOCAL] == history[selected]["digest"]


def test_archive_and_metered_resources():
    dev = json.loads((data.DATA / "dev.json").read_text(encoding="utf-8"))
    audit = json.loads((data.DATA / "blind.json").read_text(encoding="utf-8"))
    assert dev["verified_previous"] == data.archived()
    assert dev["previous_ids"] == data.PREVIOUS_IDS == 22611
    assert audit["dev_sha256"] == data.digest(data.DATA / "dev.json")
    assert set(data.PREVIOUS).isdisjoint(data.DAYS)
    assert verify.DAYS == data.DAYS and verify.POLICIES == metrics.POLICIES
    records = {d: data.load(d) for d in data.DAYS}
    assert sum(map(len, records.values())) == audit["distinct_panel_ids"]
    grid = set(product(data.DAYS, b.TASKS, b.BUCKETS, metrics.POLICIES))
    rows = read("summary.csv")
    assert len(rows) == 270
    for r in rows:
        day, task, profile, name = (r[k] for k in ("day", "task", "profile", "policy"))
        grid.remove((day, task, profile, name))
        ships = records[day]
        assert int(r["cases"]) == len(ships)
        assert int(r["zones"]) == len({s.zone for s in ships})
        assert int(r["positives"]) == sum(target(s.minutes, task) for s in ships)
        assert (int(r["seeds"]), int(r["tapes"])) == (5, 3)
        assert float(r["cvar"]) >= float(r["loss"])
        if profile == "open":
            assert not any(r[k] for k in (*page.CAPS, "feasible", "guard", "safe",
                                          "feasible_runs", "guard_runs", "safe_runs"))
            continue
        assert tuple(float(r[k]) for k in page.CAPS) == train.LIMITS[task]
        assert 0 <= int(r["safe_runs"]) <= min(int(r["feasible_runs"]), int(r["guard_runs"])) <= 15
        if name == metrics.REFERENCE:
            assert int(r["guard_runs"]) == 15 and r["guard"] == "1"
        if name in verify.METERED:
            assert 0 <= float(r["queries"]) <= float(r["query_cap"])
            assert 0 <= float(r["delay_minutes"]) <= float(r["delay_cap"])
    assert not grid


def test_matched_comparisons_and_open_ties_in_ui():
    assert page.DAYS == data.DAYS and page.FOCAL == metrics.FOCAL
    assert set(page.POLICIES) == set(metrics.POLICIES)
    summaries = {(r["day"], r["task"], r["profile"], r["policy"]): r
                 for r in read("summary.csv")}
    grid = set(product(data.DAYS, b.TASKS, b.BUCKETS, set(metrics.POLICIES) - {metrics.FOCAL}))
    pairs = read("paired.csv")
    assert len(pairs) == 240
    for r in pairs:
        key = tuple(r[k] for k in ("day", "task", "profile", "baseline"))
        grid.remove(key)
        table, focal, pair = page._comparison(*key)
        assert len(table) == 9 and pair == r and int(pair["runs"]) == 15
        assert focal == summaries[(*key[:3], metrics.FOCAL)]
        assert [row["策略"] for row in table[:2]] == [page.POLICIES[n] for n in (metrics.FOCAL, key[-1])]
        baseline = summaries[key]
        for k, v in pair.items():
            if k.startswith("delta_"):
                field = k.removeprefix("delta_")
                assert abs(float(baseline[field]) - float(focal[field]) - float(v)) < 2e-6
        if r["profile"] == "open":
            assert baseline == dict(focal, policy=key[-1])
            assert not r["joint_wins"] and int(r["ties"]) == 15
            assert all(float(v) == 0 for k, v in r.items()
                       if k.startswith("delta_") or k.endswith(("_lo", "_hi", "_wins")) and v)
    assert not grid


def test_gain_heads_use_matching_probe_support():
    grid = set(product(data.DAYS, b.TASKS, train.PROFILES, b.SEEDS, b.TAPES, ("direct", "two_stage")))
    rows = read("gain.csv")
    assert len(rows) == 600
    support = {}
    for r in rows:
        key = (r["day"], r["task"], r["profile"], int(r["seed"]), int(r["tape"]))
        grid.remove((*key, r["head"]))
        n, positives, offers, useful = (int(r[k]) for k in ("events", "positive", "offers", "useful"))
        assert n > 0 and 0 <= useful <= min(positives, offers) <= max(positives, offers) <= n
        assert offers - useful <= n - positives
        assert support.setdefault(key, (n, positives)) == (n, positives)
        assert all(isfinite(float(r[k])) for k in ("mae", "rmse", "net"))
        assert 0 <= float(r["mae"]) <= float(r["rmse"]) + 1e-10
        if r["head"] == "two_stage":
            assert 0 <= float(r["brier"]) <= 1
        else:
            assert not r["brier"]
    assert not grid
    for key in product(data.DAYS, b.TASKS, train.PROFILES):
        first, second = page._query_estimates(*key, len(b.SEEDS) * len(b.TAPES))
        assert first["可查询状态"] == second["可查询状态"] > 0
        assert first["估计方法"] == "单阶段" and second["估计方法"] == "两阶段"
