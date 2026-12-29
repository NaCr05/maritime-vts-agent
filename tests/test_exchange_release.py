"""Validate the published exchange archive offline, without fitting any model."""
from collections import Counter
import csv
from itertools import product
import json
from math import isfinite
import re

from docs.exchange import review, verify
from src.agent_rl.concurrent.data import digest
from src.agent_rl.credit import benchmark as previous
from src.agent_rl.exchange import benchmark as b, data, metrics, train
from src.agent_rl.stream.env import target
from ui import exchange_page as page


def read(name):
    with (b.ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_locked_sources_and_splits():
    spec = json.loads((b.ROOT / "lock.json").read_text(encoding="utf-8"))
    fits = spec.pop("fits")
    assert spec == b.protocol(b.ROOT)
    assert spec["previous_lock"] == digest(previous.ROOT / "lock.json")
    assert spec["dev_sha256"] == digest(data.DATA / "dev.json")
    assert spec["draws"] == 10000 and metrics.BOOTSTRAP_SEED == 20270131
    assert [(f["task"], f["seed"]) for f in fits] == list(product(b.TASKS, b.SEEDS))
    assert (len(data.TRAIN), len(data.VALID), len(data.DAYS)) == (6, 2, 15)
    assert max(data.TRAIN) < min(data.VALID) <= max(data.VALID) < min(data.DAYS)
    assert tuple(spec["dates"]) == data.DAYS == verify.DAYS == review.INITIAL + review.APPENDED
    assert tuple(spec["policies"]) == metrics.POLICIES == verify.POLICIES
    assert (metrics.FOCAL, metrics.REFERENCE) == ("exchange", "joint")
    assert set(spec["primary"]) <= set(metrics.POLICIES[:-1])
    assert set(train.VALID_TAPES).isdisjoint(b.TAPES)
    assert set(train.MODES) == set(metrics.POLICIES[-5:])


def test_exclusions_and_published_rosters():
    dev = json.loads((data.DATA / "dev.json").read_text(encoding="utf-8"))
    blind = json.loads((data.DATA / "blind.json").read_text(encoding="utf-8"))
    archived = data.archived()
    assert dev["verified_previous"] == archived and len(archived) == 29
    assert dev["previous_ids"] == data.PREVIOUS_IDS == 32852
    overlap = sum(dev["panels"][d]["historical_overlap"] for d in data.TRAIN)
    assert blind["excluded_ids"] == dev["previous_ids"] + dev["distinct_panel_ids"] - overlap
    assert blind["dev_sha256"] == digest(data.DATA / "dev.json")
    assert blind["lock_sha256"] == digest(b.ROOT / "lock.json")
    seen = set()
    for audit, dates in ((dev, (*data.TRAIN, *data.VALID)), (blind, data.DAYS)):
        assert set(audit["panels"]) == set(dates)
        count = 0
        for day in dates:
            roster = data.load(day)
            info = audit["panels"][day]
            assert digest(data.DATA / f"{day}.csv") == info["csv_sha256"]
            limit = 2400 if day in data.TRAIN else 1200
            minimum = 100 if day in data.DAYS else 250
            assert minimum <= len(roster) == info["selected"] == min(limit, info["available"])
            assert all(7 <= ship.arrival <= 11 for ship in roster)
            assert re.fullmatch("[0-9a-f]{64}", info["source_sha256"])
            if day not in data.TRAIN:
                assert info["historical_overlap"] == 0
            ids = {s.case_id for s in roster}
            assert len(ids) == len(roster) and ids.isdisjoint(seen)
            seen.update(ids)
            count += len(ids)
        assert count == audit["distinct_panel_ids"]


def test_summary_support_and_metered_resources():
    rosters = {day: data.load(day) for day in data.DAYS}
    positives = {(d, t): sum(target(ship.minutes, t) for ship in rosters[d])
                 for d, t in product(data.DAYS, b.TASKS)}
    grid = set(product(data.DAYS, b.TASKS, b.BUCKETS, metrics.POLICIES))
    rows = read("summary.csv")
    assert len(rows) == len(grid) == 810
    for r in rows:
        day, task, profile, name = (r[k] for k in ("day", "task", "profile", "policy"))
        grid.remove((day, task, profile, name))
        assert int(r["cases"]) == len(rosters[day])
        assert int(r["zones"]) == len({ship.zone for ship in rosters[day]})
        assert 0 < int(r["positives"]) == positives[day, task] < int(r["cases"])
        assert (int(r["seeds"]), int(r["tapes"])) == (5, 3)
        assert 0 <= float(r["loss"]) <= float(r["cvar"])
        assert all(0 <= float(r[k]) <= 1 for k in ("fnr", "fpr"))
        assert abs(float(r["query_cost"]) - .03 * float(r["queries"])) < 2e-6
        if profile == "open":
            assert not any(r[k] for k in (*page.CAPS, "feasible", "guard", "safe",
                                          "feasible_runs", "guard_runs", "safe_runs"))
            continue
        assert tuple(float(r[k]) for k in page.CAPS) == verify.LIMITS[task]
        for key in ("feasible", "guard"):
            assert 0 <= int(r["safe_runs"]) <= int(r[key + "_runs"]) <= 15
            assert 0 <= int(r["safe"]) <= int(r[key]) <= 1
        if name == metrics.REFERENCE:
            assert r["guard_runs"] == "15" and r["guard"] == "1"
            assert r["feasible_runs"] == r["safe_runs"] and r["feasible"] == r["safe"]
        if name in verify.METERED:
            assert 0 <= float(r["queries"]) <= float(r["query_cap"])
            assert 0 <= float(r["delay_minutes"]) <= float(r["delay_cap"])
    assert not grid


def test_paired_contrasts_and_ui_agree():
    assert page.DAYS == data.DAYS and page.FOCAL == metrics.FOCAL
    assert tuple(page.POLICIES) == metrics.POLICIES
    summaries = {(r["day"], r["task"], r["profile"], r["policy"]): r for r in read("summary.csv")}
    grid = set(product(data.DAYS, b.TASKS, b.BUCKETS, metrics.POLICIES[:-1]))
    rows = read("paired.csv")
    assert len(rows) == len(grid) == 720
    for r in rows:
        key = tuple(r[k] for k in ("day", "task", "profile", "baseline"))
        grid.remove(key)
        baseline = summaries[key]
        focal = summaries[(*key[:3], metrics.FOCAL)]
        assert r["policy"] == metrics.FOCAL and int(r["runs"]) == 15
        if key[-1] == metrics.REFERENCE:
            table, shown, pair = page._comparison(*key)
            assert shown == focal and pair == r and len(table) == 9
            assert [row["策略"] for row in table[:2]] == [page.POLICIES[n] for n in (metrics.FOCAL, key[-1])]
        for field in (*review.FIELDS, "cvar"):
            delta = float(baseline[field]) - float(focal[field])
            assert abs(delta - float(r["delta_" + field])) < 2e-6
        for k in ("loss", "fnr", "fpr", "delay", "query"):
            lo, hi = float(r[k + "_lo"]), float(r[k + "_hi"])
            assert isfinite(lo) and isfinite(hi) and lo <= hi
            assert 0 <= int(r[k + "_wins"]) <= 15
        if r["profile"] == "open":
            assert baseline == dict(focal, policy=key[-1])
            assert r["joint_wins"] == "" and int(r["ties"]) == 15
            assert all(float(v) == 0 for k, v in r.items() if k != "joint_wins"
                       and (k.startswith("delta_") or k.endswith(("_lo", "_hi", "_wins"))))
        else:
            assert 0 <= int(r["joint_wins"]) <= min(int(r["fnr_wins"]), int(r["fpr_wins"]),
                                                   int(focal["safe_runs"]), int(r["loss_wins"]) + int(r["ties"]))
    assert not grid


def test_strict_review_and_daily_ui_agree(capsys):
    rows = read("paired.csv")
    pairs = {(r["day"], r["task"], r["profile"], r["baseline"]): r for r in rows}
    for task, profile in product(b.TASKS, review.PROFILES):
        shown = page._across_days(task, profile, metrics.REFERENCE)
        assert len(shown) == 15
        for day, entry in zip(data.DAYS, shown, strict=True):
            assert entry["日期（UTC）"] == day
            assert (entry["通过"] == "是") == review.stable(pairs[day, task, profile, metrics.REFERENCE])
    review.main(b.ROOT)
    output = capsys.readouterr().out
    primary = [r for r in rows if r["profile"] != "open" and r["baseline"] in b.PRIMARY]
    assert len(primary) == 60 * len(b.PRIMARY) == 300
    assert f"Primary strict comparisons {sum(map(review.stable, primary))}/{len(primary)}" in output
    for days, count in ((review.INITIAL, 240), (review.APPENDED, 60)):
        subset = [r for r in primary if r["day"] in days]
        assert len(subset) == count
        assert f"Primary strict comparisons {sum(map(review.stable, subset))}/{count}" in output


def test_auction_counts_by_policy_seed_and_fault_tape():
    modes = metrics.POLICIES[-5:]
    grid = set(product(data.DAYS, b.TASKS, review.PROFILES, b.SEEDS, b.TAPES, modes))
    rows = read("actions.csv")
    assert len(rows) == len(grid) == 4500
    grants = Counter()
    for r in rows:
        day, task, profile, name = (r[k] for k in ("day", "task", "profile", "policy"))
        grid.remove((day, task, profile, int(r["seed"]), int(r["tape"]), name))
        auctions, contests, granted, swaps, withheld = (
            int(r[k]) for k in ("auctions", "contests", "granted", "swaps", "withheld"))
        assert auctions >= contests >= swaps >= 0
        assert granted >= swaps and withheld >= 0 and granted + withheld >= auctions
        if name == "fixed_order":
            assert swaps == 0
        grants[day, task, profile, name] += granted
    assert not grid
    # Every purchase is a billed query, even when its reply fails.
    for row in read("summary.csv"):
        key = tuple(row[k] for k in ("day", "task", "profile", "policy"))
        if key[2] in review.PROFILES and key[3] in modes:
            denominator = int(row["cases"]) * int(row["seeds"]) * int(row["tapes"])
            assert abs(grants.pop(key) / denominator - float(row["queries"])) <= 5.00001e-7
    assert not grants


def test_forecast_errors_use_paired_action_sets():
    probes = {}
    rows = read("forecasts.csv")
    assert len(rows) == 600
    for row in rows:
        key = row["day"], row["task"], row["profile"], int(row["seed"])
        models = probes.setdefault(key, {})
        assert row["model"] not in models
        n, choices = int(row["auctions"]), int(row["alternatives"])
        assert 0 < n <= choices <= n * 6
        models[row["model"]] = (int(row["tape"]), n, choices)
        for k in ("gain_mae", "gain_rmse", "later_mae", "resource_mae"):
            assert 0 <= float(row[k]) < float("inf")
        assert float(row["gain_mae"]) <= float(row["gain_rmse"]) + 1e-12
    assert set(probes) == set(product(data.DAYS, b.TASKS, review.PROFILES, b.SEEDS))
    for key, models in probes.items():
        assert set(models) == {"exchange", "linear"}
        assert models["exchange"] == models["linear"]
        assert models["exchange"][0] == b.TAPES[b.SEEDS.index(key[-1]) % len(b.TAPES)]


def test_exchange_and_control_calibration():
    spec = json.loads((b.ROOT / "lock.json").read_text(encoding="utf-8"))
    for stamp in spec["fits"]:
        assert set(stamp["profiles"]) == set(review.PROFILES)
        for fit in stamp["profiles"].values():
            assert re.fullmatch("[0-9a-f]{64}", fit["digest"])
            assert fit["interventions"] > 0
            assert 0 <= fit["best_swaps"] <= fit["contests"] <= fit["interventions"]
            assert fit["alternatives"] >= fit["interventions"] + fit["contests"]
            assert 0 <= fit["later_changes"] <= fit["alternatives"]
            assert set(fit["validation"]) == {"linear", "imitation"}
            ref = fit["reference"]
            assert ref and all(isfinite(v) for v in ref.values())
            for mode, calibration in (("exchange", fit), *fit["validation"].items()):
                history = calibration["history"]
                grid = train.PROBABILITIES if mode == "imitation" else train.THRESHOLDS
                assert tuple(c["threshold"] for c in history) == grid
                ranks = []
                for candidate in history:
                    scores = candidate["scores"]
                    assert scores.keys() == ref.keys() and all(isfinite(v) for v in scores.values())
                    ranks.append(train.rank(scores, ref, stamp["task"]))
                assert calibration["selected"] == ranks.index(min(ranks))
