"""Check the published credit experiment without retraining or downloading AIS."""
import csv
from itertools import product
import json
from math import isfinite
import re

from src.agent_rl.credit import benchmark as b, data, metrics, train, world
from src.agent_rl.stream.env import target
from ui import credit_page as page


def read(name):
    with (b.ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def locked(module):
    spec = json.loads((module.ROOT / "lock.json").read_text(encoding="utf-8"))
    fits = spec.pop("fits")
    assert spec == module.protocol(module.ROOT)
    assert [(f["task"], f["seed"]) for f in fits] == list(product(b.TASKS, b.SEEDS))
    return spec, fits


def test_historical_selection_and_frozen_credit_thresholds():
    prev = b.baseline.previous
    _, previous = locked(prev)
    spec, current = locked(b)
    assert spec["previous_lock"] == data.digest(prev.ROOT / "lock.json")
    assert spec["draws"] == 10000 and spec["horizon"] == 6
    assert set(train.TRAIN + train.VALID) <= set(data.PREVIOUS)
    assert max(train.TRAIN) < min(train.VALID) <= max(train.VALID) < min(data.DAYS)
    assert set(train.VALID_TAPES).isdisjoint(b.TAPES)
    for prior, stamp in zip(previous, current, strict=True):
        task = stamp["task"]
        assert stamp["profiles"].keys() == set(train.PROFILES)
        for profile, fit in stamp["profiles"].items():
            # Replay the earlier choice, including first-candidate tie breaking.
            old_scores = [prev.train.rank(r["scores"][profile], prior["reference"][profile], task)
                          for r in prior["history"]]
            old_index = old_scores.index(min(old_scores))
            assert old_index == prior["selected"][profile]
            digests = prior["models"][profile]
            assert digests["deadline"] == prior["history"][old_index]["digest"]
            assert re.fullmatch("[0-9a-f]{64}", digests["one_stage"])

            assert re.fullmatch("[0-9a-f]{64}", fit["digest"])
            assert fit["interventions"] > 0
            for key in ("peer_changes", "later_changes"):
                assert 0 <= fit[key] <= fit["interventions"]
            history, ref = fit["history"], fit["reference"]
            assert [r["threshold"] for r in history] == spec["thresholds"]
            assert all(isfinite(v) for v in ref.values())
            ranks = []
            for candidate in history:
                scores = candidate["scores"]
                assert scores.keys() == ref.keys() and all(isfinite(v) for v in scores.values())
                ranks.append(train.rank(scores, ref, task))
            best = ranks.index(min(ranks))
            assert fit["selected"] == best
            assert history[best]["threshold"] == train.THRESHOLDS[best]


def test_new_panels_and_metered_resources():
    dev = json.loads((data.DATA / "dev.json").read_text(encoding="utf-8"))
    audit = json.loads((data.DATA / "blind.json").read_text(encoding="utf-8"))
    assert dev["verified_previous"] == data.archived()
    assert dev["previous_ids"] == data.PREVIOUS_IDS == 28611
    assert audit["dev_sha256"] == data.digest(data.DATA / "dev.json")
    assert data.DAYS == ("2026-05-19", "2026-05-30", "2026-06-08", "2026-06-16", "2026-06-28")
    assert set(data.PREVIOUS).isdisjoint(data.DAYS)
    records = {day: data.load(day) for day in data.DAYS}
    assert sum(map(len, records.values())) == audit["distinct_panel_ids"]
    positives = {(day, task): sum(target(s.minutes, task) for s in records[day])
                 for day, task in product(data.DAYS, b.TASKS)}
    metered = {"deadline", "one_stage", *world.VARIANTS}
    grid = set(product(data.DAYS, b.TASKS, b.BUCKETS, metrics.POLICIES))
    rows = read("summary.csv")
    assert len(rows) == 270
    for r in rows:
        day, task, profile, policy = (r[k] for k in ("day", "task", "profile", "policy"))
        grid.remove((day, task, profile, policy))
        assert int(r["cases"]) == len(records[day])
        assert int(r["zones"]) == len({s.zone for s in records[day]})
        assert int(r["positives"]) == positives[day, task]
        assert (int(r["seeds"]), int(r["tapes"])) == (5, 3)
        assert float(r["cvar"]) >= float(r["loss"]) >= 0
        if profile == "open":
            assert not any(r[k] for k in (*page.CAPS, "feasible", "guard", "safe",
                                          "feasible_runs", "guard_runs", "safe_runs"))
            continue
        assert tuple(float(r[k]) for k in page.CAPS) == train.LIMITS[task]
        for key in ("feasible", "guard"):
            assert 0 <= int(r["safe_runs"]) <= int(r[key + "_runs"]) <= 15
        if policy == metrics.REFERENCE:
            # Both the recall and the tail reference are the deadline policy.
            assert r["guard_runs"] == "15" and r["guard"] == "1"
            assert r["feasible_runs"] == r["safe_runs"] and r["feasible"] == r["safe"]
        if policy in metered:
            assert 0 <= float(r["queries"]) <= float(r["query_cap"])
            assert 0 <= float(r["delay_minutes"]) <= float(r["delay_cap"])
    assert not grid


def test_paired_archive_and_ui_agree_including_open_ties():
    assert page.DAYS == data.DAYS and page.FOCAL == metrics.FOCAL == "joint"
    assert tuple(page.POLICIES) == metrics.POLICIES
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
        for field in ("loss", "fnr", "fpr", "queries", "delay_minutes", "cvar"):
            delta = float(baseline[field]) - float(focal[field])
            assert abs(delta - float(pair["delta_" + field])) < 2e-6
        if r["profile"] == "open":
            assert baseline == dict(focal, policy=key[-1])
            assert not r["joint_wins"] and int(r["ties"]) == 15
            assert all(float(v) == 0 for k, v in r.items() if k != "joint_wins"
                       and (k.startswith("delta_") or k.endswith(("_lo", "_hi", "_wins"))))
        else:
            assert 0 <= int(r["joint_wins"]) <= min(int(r[k]) for k in ("fnr_wins", "fpr_wins"))
            assert int(r["joint_wins"]) <= int(focal["safe_runs"])
    assert not grid


def test_matched_intervention_effects():
    expected = set(product(data.DAYS, b.TASKS, train.PROFILES, b.SEEDS, b.TAPES))
    errors = {"balance_mae", "wait_mae", "urgent_mae", "load_mae", "bucket_mae", "zero_wait_mae",
              "zero_balance_mae", "simple_load_mae", "joint_mae", "own_mae", "peer_mae", "future_mae"}
    rows = read("effects.csv")
    assert len(rows) == 300
    for r in rows:
        assert r.keys() == errors | {"day", "task", "profile", "seed", "tape",
                                    "events", "peer_changes", "future_changes"}
        expected.remove((r["day"], r["task"], r["profile"], int(r["seed"]), int(r["tape"])))
        n = int(r["events"])
        assert n > 0
        assert all(0 <= int(r[k]) <= n for k in ("peer_changes", "future_changes"))
        assert all(isfinite(float(r[k])) and float(r[k]) >= 0 for k in errors)
    assert not expected
