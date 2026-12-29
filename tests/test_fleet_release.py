"""Verify the public freeze, blind panels, benchmark tables and UI agree offline."""
import csv
import json
from itertools import product

from src.agent_rl.fleet import benchmark as b
from src.agent_rl.fleet.prepare import FILES
from src.agent_rl.stream.env import target
from src.agent_rl.stream.risk import RULES
from ui.fleet_page import _comparison


def test_release_lock_and_disjoint_panel_manifest():
    lock = json.loads((b.DATA / "lock.json").read_text(encoding="utf-8"))
    fits = lock.pop("fits")
    assert lock == b.protocol()
    assert [(f["task"], f["seed"]) for f in fits] == list(product(b.TASKS, b.SEEDS))
    earlier = json.loads((b.ARCHIVE / "risk/protocol.json").read_text(encoding="utf-8"))
    rules = {(r["task"], r["seed"]): r["validation"]
             for r in earlier["settings"] if r["scenario"] == "nominal"}
    for fit in fits:
        baseline = rules[fit["task"], fit["seed"]]
        for name in ("risk_sl", "risk_voi"):
            assert vars(RULES[fit["rules"][name]]) == baseline[name]["rule"]
        assert set(fit["decisions"]) == {"myopic", "fleet_q", "residual"}
        assert all(len(d) == 64 for d in fit["decisions"].values())
    audit = json.loads((b.DATA / "cases/audit.json").read_text(encoding="utf-8"))
    assert audit["verified_january"] == {"train": 2400, "validation": 500, "winter": 700, "pacific": 700}
    panels = b.read_panels(b.DATA / "cases")
    ids = {c.case_id for group in panels.values() for c in group}
    assert len(ids) == audit["distinct_panel_ids"] == b.PER_DAY * len(b.DAYS)
    for day, group in panels.items():
        info = audit["panels"][day]
        assert info["source_sha256"] == FILES[f"ais-{day}.parquet"]
        assert info["candidates"] - info["excluded_january"] - info["excluded_earlier_days"] == info["available"]
        assert info["available"] >= info["selected"] == sum(info["regions"].values()) == len(group)
        assert info["observed_minutes"] == sum(80 - c.minutes.count(".") for c in group)


def _table(name, column):
    with (b.DATA / name).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    result = {(r["day"], r["task"], int(r["budget"]), r[column]): r for r in rows}
    assert len(result) == len(rows)
    return result


def test_paired_release_and_budget_guard():
    panels = b.read_panels(b.DATA / "cases")
    summary = _table("summary.csv", "policy")
    paired = _table("paired.csv", "baseline")
    assert set(summary) == set(product(b.DAYS, b.TASKS, b.BUDGETS, b.POLICIES))
    assert set(paired) == {k for k in summary if k[-1] != "residual"}
    for (day, task, budget, policy), row in summary.items():
        assert int(row["positives"]) == sum(target(c.minutes, task) for c in panels[day])
        assert int(row["cases"]) == b.PER_DAY == int(row["fleets"]) * b.SIZE
        assert int(row["seeds"]) == len(b.SEEDS) and int(row["tapes"]) == len(b.TAPES)
        assert 0 <= float(row["failures"]) <= float(row["queries"]) <= budget / b.SIZE
        assert abs(float(row["first_loss"]) + float(row["last_loss"]) - 2 * float(row["loss"])) < 3e-6
        if policy == "residual":
            continue
        pair = paired[day, task, budget, policy]
        focal = summary[day, task, budget, "residual"]
        for key in ("loss", "fnr", "fpr", "queries", "last_loss"):
            assert abs(float(row[key]) - float(focal[key]) - float(pair["delta_" + key])) < 2e-6
        if budget == 16 and policy == "risk_sl":
            assert dict(row, policy="residual") == focal
            assert int(pair["ties"]) == int(pair["runs"]) == 15
            assert float(pair["loss_lo"]) == float(pair["loss_hi"]) == 0


def test_every_archived_comparison_renders():
    for key, pair in _table("paired.csv", "baseline").items():
        table, _, delta, lo, hi, wins, ties, runs = _comparison(*key)
        assert len(table) == len(b.POLICIES)
        assert (delta, lo, hi) == tuple(float(pair[k]) for k in ("delta_loss", "loss_lo", "loss_hi"))
        assert wins + ties <= runs == len(b.SEEDS) * len(b.TAPES)
