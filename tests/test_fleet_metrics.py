"""Fleet pairing, budget exhaustion, and queue-level uncertainty."""
from itertools import product

import numpy as np
import pytest

from src.agent_rl.fleet.metrics import report, summarize


def _rows():
    for seed, tape, policy, fleet, pos in product((11, 23), (29, 53), ("base", "residual"), "ab", range(8)):
        base = policy == "base"
        target = pos in (0, 3)
        # Whole-fleet differences (+1, -1) plus a seed shift that cancels.
        delta = (1 if fleet == "a" else -1) + (1 if seed == 11 else -1)
        yield dict(day="d1", task="slow", budget=2, policy=policy, seed=seed, tape=tape, fleet=fleet,
                   position=pos, vessel=f"{fleet}{pos}", target=target,
                   alert=(pos in (3, 4)) if base else target, tick=int(base), queries=int(base and pos < 2),
                   failures=int(base and pos == 0), override=not base and pos == 0, loss=2 + delta if base else 2,
                   before=max(0, 2 - pos) if base else 2)


def test_matched_runs_and_whole_fleet_interval():
    (base, residual), [pair] = summarize(_rows(), draws=500)
    assert (base["fleets"], base["cases"], base["positives"], base["seeds"], base["tapes"]) == (2, 16, 4, 2, 2)
    assert (base["empty"], base["queries"], base["failures"], base["delay_minutes"]) == (0.75, 0.25, 0.125, 10)
    assert (residual["empty"], residual["overrides"], residual["fpr"]) == (0, 0.125, 0)
    assert pair["baseline"] == "base" and pair["policy"] == "residual"
    assert (pair["loss_wins"], pair["ties"], pair["runs"]) == (2, 0, 4)
    assert (pair["loss_lo"], pair["delta_loss"], pair["loss_hi"]) == (-1, 0, 1)
    assert (pair["delta_fnr"], pair["delta_fpr"], pair["delta_queries"]) == (0.5, 0.166667, 0.25)


def test_absent_class_and_late_loss():
    rows = [dict(r, target=True, loss=int(r["position"] >= 4 and r["policy"] == "base")) for r in _rows()]
    (base, _), [pair] = summarize(rows, draws=100)
    assert base["fpr"] is None and pair["delta_fpr"] is None
    assert (base["first_loss"], base["last_loss"], pair["delta_last_loss"]) == (0, 1, 1)
    assert (pair["delta_loss"], pair["loss_lo"], pair["loss_hi"]) == (0.5, 0.5, 0.5)


def test_order_invariant_and_exclusive_output(tmp_path):
    rows = list(_rows())
    rows += [dict(r, task="sparse", target=not r["target"]) for r in rows]
    rows += [dict(r, day="d2", vessel="d2" + r["vessel"]) for r in rows]
    first, second = tmp_path / "a", tmp_path / "b"
    expected = report(iter(rows), first, draws=100)
    np.random.default_rng(7).shuffle(rows)
    assert report(rows, second, draws=100) == expected
    for file in ("summary.csv", "paired.csv"):
        assert (first / file).read_bytes() == (second / file).read_bytes()
    (first / "summary.csv").unlink()
    with pytest.raises(FileExistsError):
        report(rows, first)
    assert not (first / "summary.csv").exists()


def test_incomplete_or_inconsistent_panel_rejected():
    rows = list(_rows())
    for bad in ([], rows[:-1], rows + rows[:1], [r for r in rows if r["position"] != 0],
                [r for r in rows if r["policy"] == "base"],
                [r for r in rows if r["seed"] == 11 or r["tape"] == 53]):
        with pytest.raises(ValueError):
            summarize(bad, draws=10)
    for edit in (dict(queries=3), dict(position=8), dict(target=False), dict(before=1),
                 dict(loss=float("inf")), dict(failures=2), dict(vessel="a1"), dict(override=0)):
        with pytest.raises(ValueError):
            summarize([dict(rows[0], **edit), *rows[1:]], draws=10)
    # A failed call still consumes its credit.
    with pytest.raises(ValueError, match="budget transition"):
        summarize([rows[0], dict(rows[1], before=2), *rows[2:]], draws=10)
