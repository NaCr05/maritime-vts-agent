"""Internal consistency of the published five-date evaluation."""
import csv
from itertools import product
import json
from math import isfinite

from src.agent_rl.cvar import benchmark as b, control, data, metrics, objective
from src.agent_rl.stream.env import target
from ui import cvar_page


def read(name):
    with (b.ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_policy_selection_and_locked_sources():
    spec = json.loads((b.ROOT / "lock.json").read_text(encoding="utf-8"))
    fits = spec.pop("fits")
    assert spec == b.protocol(b.ROOT)
    assert [(s["task"], s["seed"]) for s in fits] == list(product(b.TASKS, b.SEEDS))
    for s in fits:
        assert set(s["fits"]) == set(control.VARIANTS)
        for variant, result in s["fits"].items():
            history = result["rounds"]
            assert len(history) == control.STEPS
            p = objective.initial(variant)
            for step, r in enumerate(history):
                assert len(r["digest"]) == 64
                assert p == objective.Prices(**r["prices"])
                p = objective.update(p, list(r["scores"].values()), s["task"], variant, step)
            for k in control.PROFILES:
                ranks = [control.rank(r["scores"][k], s["task"], variant) for r in history]
                index = min(range(len(ranks)), key=ranks.__getitem__)
                assert index == result["selected"][k]
                assert result["fallback"][k] == ranks[index][0]
                if variant == metrics.FOCAL:
                    assert (s["load_only"][k] is None) == result["fallback"][k]


def test_archive_and_measured_roster():
    dev = json.loads((data.DATA / "dev.json").read_text(encoding="utf-8"))
    audit = json.loads((data.DATA / "blind.json").read_text(encoding="utf-8"))
    assert audit["dev_sha256"] == data.digest(data.DATA / "dev.json")
    assert dev["previous_ids"] == 16611 and dev["verified_previous"] == data.archived()
    assert not set(data.PREVIOUS) & set(data.DAYS)
    assert max(control.CALIBRATION) < min(data.DAYS)
    assert not set(b.TAPES) & set(control.CAL_TAPES)
    records = {d: data.load(d) for d in data.DAYS}
    assert sum(map(len, records.values())) == audit["distinct_panel_ids"]
    summaries = read("summary.csv")
    assert len(summaries) == 270
    panels = set(product(data.DAYS, b.TASKS, b.BUCKETS, metrics.POLICIES))
    for r in summaries:
        day, task, profile, name = (r[k] for k in ("day", "task", "profile", "policy"))
        panels.remove((day, task, profile, name))
        ships = records[day]
        assert len(ships) == int(r["cases"])
        assert int(r["positives"]) == sum(target(s.minutes, task) for s in ships)
        assert int(r["zones"]) == len({s.zone for s in ships})
        assert float(r["cvar"]) >= float(r["loss"])
        if profile == "open":
            assert not any(r[k] for k in ("feasible", "safe", "guard", "safe_runs", "guard_runs"))
        else:
            assert 0 <= int(r["safe_runs"]) <= min(int(r["guard_runs"]), int(r["feasible_runs"])) <= 15
            assert int(r["safe"]) <= min(int(r["feasible"]), int(r["guard"]))
            assert tuple(float(r[k]) for k in cvar_page.CAPS) == control.LIMITS[task]
    assert not panels


def test_all_comparisons_and_guard():
    assert set(cvar_page.POLICIES) == set(metrics.POLICIES)
    assert cvar_page.DAYS == data.DAYS
    grid = set(product(data.DAYS, b.TASKS, b.BUCKETS, set(metrics.POLICIES) - {metrics.FOCAL}))
    pairs = read("paired.csv")
    assert len(pairs) == 240
    for r in pairs:
        key = tuple(r[k] for k in ("day", "task", "profile", "baseline"))
        grid.remove(key)
        table, _, pair = cvar_page._comparison(*key)
        assert len(table) == 9 and pair == r and int(pair["runs"]) == 15
        if r["profile"] == "open":
            assert not r["joint_wins"] and int(r["ties"]) == 15
            assert all(float(v) == 0 for k, v in r.items() if k.startswith("delta_"))
    assert not grid


def test_diagnostics_use_only_guard_eligible_policies():
    spec = json.loads((b.ROOT / "lock.json").read_text(encoding="utf-8"))
    fits = {(s["task"], s["seed"]): s["fits"][metrics.FOCAL] for s in spec["fits"]}
    grid = set(product(data.DAYS, b.TASKS, control.PROFILES, b.SEEDS, b.TAPES))
    rows = read("returns.csv")
    assert len(rows) == 300
    for r in rows:
        key = (r["day"], r["task"], r["profile"], int(r["seed"]), int(r["tape"]))
        grid.remove(key)
        assert int(r["fallback"]) == fits[key[1], key[3]]["fallback"][key[2]]
        if int(r["fallback"]):
            assert int(r["events"]) == 0
        for k, v in r.items():
            if k.startswith(("raw_", "task_")):
                if int(r["events"]):
                    assert isfinite(float(v)) and float(v) >= 0
                    if k.endswith("sign"):
                        assert float(v) <= 1
                else:
                    assert not v
    assert not grid
