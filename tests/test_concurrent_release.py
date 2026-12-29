"""Offline checks of the experiment snapshot and all dashboard comparisons."""
import csv
from itertools import product
import json

import pytest

from src.agent_rl.concurrent import benchmark as b
from src.agent_rl.concurrent import data
from src.agent_rl.stream.env import target
from ui.concurrent_page import _comparison


def _read(name, key):
    with (b.ROOT / name).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    index = {(r["day"], r["task"], r["profile"], r[key]): r for r in rows}
    assert len(rows) == len(index)
    return index


def test_concurrent_freeze_and_panel_provenance():
    lock = json.loads((b.ROOT / "lock.json").read_text(encoding="utf-8"))
    stamps = lock.pop("fits")
    assert lock == b.protocol(b.ROOT)
    assert [(s["task"], s["seed"]) for s in stamps] == list(product(b.TASKS, b.SEEDS))
    for s in stamps:
        assert set(s["reserve"]) == {"tight", "medium"}
        assert all(len(x) == 64 for x in [s["worker"], *s["reserve"].values()])
    dev, valid = b.develop(b.ROOT)
    blind = json.loads((data.DATA / "blind.json").read_text(encoding="utf-8"))
    assert blind["dev_sha256"] == lock["dev_sha256"]
    assert set(blind["panels"]) == set(data.DAYS)
    ids = {s.case_id for s in dev + valid}
    for day, meta in blind["panels"].items():
        panel = data.load(day)
        assert meta["candidates"] - meta["excluded_previous_days"] - meta["excluded_development"] == meta["available"]
        assert min(data.LIMITS[day], meta["available"]) == len(panel)
        assert meta["observed_minutes"] == sum(80 - r.minutes.count(".") for r in panel)
        ids.update(r.case_id for r in panel)
    assert len(ids) == len(dev) + len(valid) + blind["distinct_panel_ids"]
    assert not (data.DATA / data.EXCLUSIONS).exists()


def test_concurrent_summary_and_guard():
    summary = _read("summary.csv", "policy")
    assert set(summary) == set(product(data.DAYS, b.TASKS, b.BUCKETS, b.POLICIES))
    for day in data.DAYS:
        records = data.load(day)
        for task in b.TASKS:
            positives = sum(target(s.minutes, task) for s in records)
            for profile, policy in product(b.BUCKETS, b.POLICIES):
                row = summary[day, task, profile, policy]
                assert int(row["positives"]) == positives and int(row["cases"]) == len(records)
                assert int(row["zones"]) == len({s.zone for s in records})
                assert int(row["seeds"]) == len(b.SEEDS) and int(row["tapes"]) == len(b.TAPES)
                assert 0 <= float(row["failures"]) <= float(row["queries"]) <= 2
                assert 0 <= float(row["delay_minutes"]) <= 50
                assert sum(float(row[k]) for k in ("proactive", "deferred", "skipped")) <= 1.000002
                if profile == "open" and policy != "risk_voi":
                    assert row == dict(summary[day, task, profile, "risk_sl"], policy=policy)
                    assert row["denied"] == "0.0"


def test_concurrent_paired_tables_and_all_dashboard_options():
    summary = _read("summary.csv", "policy")
    paired = _read("paired.csv", "baseline")
    assert set(paired) == {key for key in summary if key[3] != "residual"}
    for key, comparison in paired.items():
        table, focal, delta, lo, hi, wins, ties, runs = _comparison(*key)
        assert len(table) == len(b.POLICIES) and wins + ties <= runs == 15
        assert (delta, lo, hi) == tuple(float(comparison[k]) for k in ("delta_loss", "loss_lo", "loss_hi"))
        for col in ("loss", "fnr", "fpr", "queries"):
            assert float(comparison["delta_" + col]) == pytest.approx(
                float(summary[key][col]) - float(focal[col]), abs=1.1e-6)
        if key[2] == "open" and key[3] != "risk_voi":
            assert ties == runs and lo == hi == 0


def test_traffic_bands_by_clock_and_matched_counts():
    from collections import Counter
    from runpy import run_path
    traffic = run_path(str(b.ROOT / "traffic.py"))["traffic"]
    points = {"a": ("x", 8), "b": ("x", 9), "c": ("x", 13),
              "d": ("x", 13), "e": ("x", 14), "f": ("y", 14)}
    assert traffic(points) == {"a": "light", "b": "light", "c": "busy",
                               "d": "busy", "e": "busy", "f": "light"}
    points.pop("b")
    assert traffic(points)["e"] == "light"
    bands = _read("traffic.csv", "load")
    summary = _read("summary.csv", "policy")
    assert set(bands) == set(product(data.DAYS, b.TASKS, ("tight", "medium"), ("busy", "light")))
    for day in data.DAYS:
        records = data.load(day)
        by_clock = Counter((r.zone, r.arrival) for r in records)
        heavy = sum(sum(by_clock[r.zone, r.arrival - i] for i in range(6)) >= 4 for r in records)
        for task, profile in product(b.TASKS, ("tight", "medium")):
            key = day, task, profile
            busy, light = (bands[(*key, name)] for name in ("busy", "light"))
            assert int(busy["cases"]) == heavy and int(light["cases"]) == len(records) - heavy
            for row in (busy, light):
                assert int(row["rows"]) == 15 * int(row["cases"])
                assert 0 <= int(row["calls"]) <= int(row["paths"]) <= int(row["rows"])
                assert 0 <= int(row["alerts"]) <= int(row["paths"])
            for name in ("risk_sl", "priority_sl", "veto", "local", "residual"):
                loss = sum(float(r[name]) * int(r["cases"]) for r in (busy, light)) / len(records)
                assert loss == pytest.approx(float(summary[(*key, name)]["loss"]), abs=6e-7)
