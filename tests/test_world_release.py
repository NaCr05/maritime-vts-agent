"""Verify the archive, including all date/task/profile/dashboard combinations."""
import csv
from itertools import product
import json

import pytest

from src.agent_rl.concurrent import data as previous
from src.agent_rl.stream.env import target
from src.agent_rl.world import benchmark as b, control, data, metrics
from ui import world_page


def read(name):
    with (b.ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_frozen_sources_and_dual_history():
    lock = json.loads((b.ROOT / "lock.json").read_text(encoding="utf-8"))
    fits = lock.pop("fits")
    assert lock == b.protocol(b.ROOT)
    assert set(b.POLICIES) == metrics.POLICIES == set(world_page.POLICIES)
    assert world_page.DAYS == data.DAYS
    assert [(f["task"], f["seed"], f["profile"]) for f in fits] == list(
        product(b.TASKS, b.SEEDS, control.PROFILES))
    for fit in fits:
        task, h = fit["task"], fit["history"]
        assert 1 <= len(h) <= control.ROUNDS
        assert fit["best"] == min(range(len(h)), key=lambda i: control.rank(h[i], task))
        assert len({fit[k] for k in ("selected", "unconstrained", "exogenous")}) >= 2
        prices = (0., 0., 0.)
        for step, row in enumerate(h):
            assert step == row["step"] and row["prices"] == pytest.approx(prices)
            prices = control.update(prices, row, task, step)


def test_data_lineage_and_panel_rosters():
    dev = json.loads((data.DATA / "dev.json").read_text(encoding="utf-8"))
    blind = json.loads((data.DATA / "blind.json").read_text(encoding="utf-8"))
    assert dev["verified_previous"] == {
        day: data.digest(previous.DATA / f"{day}.csv") for day in data.PREVIOUS}
    assert dev["previous_ids"] == 8300
    assert blind["dev_sha256"] == data.digest(data.DATA / "dev.json")
    assert len(set((*data.PREVIOUS, *data.DEV, *data.DAYS))) == 14
    assert sum(len(data.load(day)) for day in data.DEV) == dev["distinct_panel_ids"] == 2400
    panels = {day: data.load(day) for day in data.DAYS}
    assert sum(map(len, panels.values())) == blind["distinct_panel_ids"]
    summary = read("summary.csv")
    assert len(summary) == 240
    roster = {}
    for day, task in product(data.DAYS, b.TASKS):
        ships = panels[day]
        roster[day, task] = (len(ships), len({s.zone for s in ships}),
                             sum(target(s.minutes, task) for s in ships))
    for row in summary:
        assert tuple(int(row[k]) for k in ("cases", "zones", "positives")) == roster[row["day"], row["task"]]
        assert (row["seeds"], row["tapes"]) == ("5", "3")
        if row["profile"] == "open":
            assert not any(row[k] for k in (*world_page.CAPS, "feasible", "feasible_runs"))
            continue
        caps = control.LIMITS[row["task"]]
        assert tuple(float(row[k]) for k in world_page.CAPS) == caps
        slack = [bound - float(row[k]) for bound, k in zip(caps, ("fpr", "delay_minutes", "queries"))]
        if abs(min(slack)) > 1e-6:
            assert int(row["feasible"]) == int(min(slack) > 0)


def test_all_paired_results_render_and_preserve_open_guard():
    pairs = read("paired.csv")
    choices = set(b.POLICIES) - {metrics.FOCAL}
    assert len(pairs) == 210
    assert {(r["day"], r["task"], r["profile"], r["baseline"]) for r in pairs} == set(
        product(data.DAYS, b.TASKS, b.BUCKETS, choices))
    for row in pairs:
        args = [row[k] for k in ("day", "task", "profile", "baseline")]
        table, focal, pair = world_page._comparison(*args)
        assert pair == row and len(table) == 8 and int(pair["runs"]) == 15
        if row["profile"] == "open":
            assert not pair["joint_wins"]
            if row["baseline"] != "risk_voi":
                assert int(pair["ties"]) == 15
                assert all(float(value) == 0 for k, value in pair.items() if k.startswith("delta_"))
        else:
            assert int(pair["joint_wins"]) <= int(focal["feasible_runs"])


def test_forecasts_match_opportunities():
    rows = read("forecast.csv")
    grid = set(product(data.DAYS, b.TASKS, control.PROFILES, b.SEEDS, b.TAPES))
    assert len(rows) == len(grid) == 300
    for row in rows:
        grid.remove((row["day"], row["task"], row["profile"], int(row["seed"]), int(row["tape"])))
        assert row["policy"] == metrics.FOCAL and int(row["events"]) >= 0
        for kind in ("action", "pooled"):
            if int(row["events"]):
                assert 0 <= float(row[kind + "_brier"]) <= 2
                assert 0 <= float(row[kind + "_mae"]) <= 8
            else:
                assert not row[kind + "_brier"] and not row[kind + "_mae"]
