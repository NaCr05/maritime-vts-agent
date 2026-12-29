"""Synthetic zone pairing, query timing and interval checks."""
from itertools import product

import numpy as np
import pytest

from src.agent_rl.concurrent.metrics import report, summarize


def _rows():
    for seed, tape, policy, i in product((11, 23), (29, 53), ("risk_sl", "residual"), range(4)):
        reference = policy == "risk_sl"
        first = ((-1, 5, 0, 2) if reference else (2, 0, 4, -1))[i]
        target = i in (0, 2)
        alert = i in (0, 1) if reference else target
        # One vessel in A with difference +1. Three in B with difference -1 each.
        # The seed perturbation cancels inside each zone before resampling.
        diff = (1 if i == 0 else -1) + (1 if seed == 11 else -1)
        path = "WWWWW" if first < 0 else "W" * first + "Q" + "W" * (5 - first)
        yield dict(day="d1", task="slow", profile="tight", policy=policy, seed=seed, tape=tape,
                   zone="A" if i == 0 else "B", vessel=f"v{i}", arrival=7 + i,
                   target=target, alert=alert, tick=5, queries=int(first >= 0), failures=int(first == 4),
                   loss=2 + diff if reference else 2, peak=1 if i == 0 else 3, denied=int(first < 0),
                   first_query=first, path=path + ("A" if alert else "C"))


def test_unequal_zone_sizes_use_resampled_vessel_counts():
    (residual, ref), [pair] = summarize(_rows(), draws=500)
    assert (ref["zones"], ref["cases"], ref["positives"], ref["seeds"], ref["tapes"]) == (2, 4, 2, 2, 2)
    assert (ref["loss"], residual["loss"], pair["delta_loss"]) == (1.5, 2, -0.5)
    assert (pair["loss_lo"], pair["loss_hi"]) == (-1, 1)
    assert (pair["runs"], pair["loss_wins"], pair["ties"]) == (4, 2, 0)
    assert (pair["delta_fnr"], pair["delta_fpr"], pair["delta_queries"]) == (0.5, 0.5, 0)


def test_first_query_changes_are_paired_to_the_same_ship_and_run():
    rows = list(_rows())
    # Alternate tapes swap the final and immediate reference queries.
    for row in rows:
        if row["policy"] == "risk_sl" and row["tape"] == 53 and row["vessel"] in ("v1", "v2"):
            if row["vessel"] == "v1":
                row.update(first_query=0, path="QWWWWWA")
            else:
                row.update(first_query=5, path="WWWWWQC")
    (residual, ref), _ = summarize(reversed(rows), draws=100)
    assert (ref["proactive"], ref["deferred"], ref["skipped"]) == (0, 0, 0)
    assert (residual["proactive"], residual["deferred"], residual["skipped"]) == (0.5, 0.125, 0.25)
    assert (residual["queries"], residual["failures"], residual["denied"]) == (0.75, 0.25, 0.25)
    assert (residual["concurrent"], residual["delay_minutes"], residual["early"]) == (0.75, 50, 0.75)
    assert ref["early"] == 0.5


def test_multiple_panels_one_pass_and_absent_class(tmp_path):
    rows = list(_rows())
    sparse = [dict(r, task="sparse", target=True, loss=1) for r in rows]
    more = [dict(r, day="d2", vessel="other-" + r["vessel"]) for r in rows + sparse]
    first, second = tmp_path / "a", tmp_path / "b"
    expected = report(iter(rows + sparse + more), first, draws=100)
    rng = np.random.default_rng(7)
    rng.shuffle(rows)
    rng.shuffle(sparse)
    assert report(iter(more + sparse + rows), second, draws=100) == expected
    for r in expected[1]:
        if r["task"] == "sparse":
            assert r["delta_fpr"] is None
            assert (r["loss_lo"], r["loss_hi"], r["ties"]) == (0, 0, 4)
    for file in ("summary.csv", "paired.csv"):
        assert (first / file).read_bytes() == (second / file).read_bytes()
    (first / "summary.csv").unlink()
    with pytest.raises(FileExistsError):
        report(rows, first)
    assert not (first / "summary.csv").exists()


def test_reject_missing_or_unmatched_records():
    rows = list(_rows())
    other = [dict(r, profile="medium") for r in rows]
    for bad in ([], rows[:-1], rows + rows[:1], rows + other + rows,
                [r for r in rows if r["policy"] == "residual"],
                [r for r in rows if r["seed"] == 11 or r["tape"] == 53],
                rows + [r for r in other if r["vessel"] != "v0"],
                rows + [dict(r, target=not r["target"]) for r in other],
                rows + [dict(r, day="d2") for r in rows]):
        with pytest.raises(ValueError):
            summarize(bad, draws=10)
    for edit in (dict(zone="B"), dict(arrival=99), dict(target=False), dict(alert=1),
                 dict(loss=float("nan")), dict(peak=2), dict(queries=1), dict(denied=-1),
                 dict(first_query=5), dict(failures=1), dict(path="")):
        with pytest.raises(ValueError):
            summarize([dict(rows[0], **edit), *rows[1:]], draws=10)
