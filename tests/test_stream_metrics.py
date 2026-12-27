"""Separate conditional vessel uncertainty from variation across fitted runs."""
from itertools import product

import numpy as np
import pytest

from src.agent_rl.stream.metrics import report, summarize


def _rows():
    for seed, tape, policy, vessel in product((0, 1), (17, 29), ("rl", "fixed"), "abc"):
        other = {"a": 4, "b": 1, "c": {(0, 17): 0, (0, 29): 1, (1, 17): 3, (1, 29): 4}[seed, tape]}
        yield dict(split="test", task="fast", scenario="noise", policy=policy, seed=seed,
                   tape=tape, vessel=vessel, target=vessel == "a", alert=seed == 0 and vessel != "c",
                   tick={"a": 0, "b": 3, "c": 5}[vessel], queries=seed,
                   failures=int(seed == 1 and vessel == "b"), loss=2 if policy == "rl" else other[vessel])


def test_vessel_costs_and_run_stability_use_different_units():
    summary, paired, stability = summarize(_rows(), draws=500)
    assert len(summary) == 2 and len(paired) == len(stability) == 1
    rl = next(row for row in summary if row["policy"] == "rl")
    assert (rl["cases"], rl["positives"], rl["seeds"], rl["tapes"]) == (3, 1, 2, 2)
    assert (rl["loss"], rl["fp"], rl["fn"], rl["fpr"], rl["fnr"]) == (2, 0.5, 0.5, 0.25, 0.5)
    assert (rl["delay_minutes"], rl["early"], rl["immediate"]) == (26.666667, 0.666667, 0.333333)
    assert (rl["queries"], rl["failures"]) == (0.5, 0.166667)
    p, s = paired[0], stability[0]
    # Vessel differences [+2, -1, 0]. Run differences [-1, 0, 2, 3] / 3.
    assert (p["policy"], p["baseline"], p["delta_loss"]) == ("rl", "fixed", 0.333333)
    assert p["loss_lo"] < p["delta_loss"] < p["loss_hi"]
    assert (p["wins"], p["ties"], p["losses"]) == (1, 1, 1)
    assert (s["runs"], s["wins"], s["ties"], s["losses"]) == (4, 2, 1, 1)
    assert (s["min_delta"], s["max_delta"]) == (-0.333333, 1)


def test_reversed_winners_cancel_before_vessel_bootstrap():
    rows = [dict(r, loss=int((r["policy"] == "rl") == (r["tape"] == 17))) for r in _rows()]
    other = [dict(r, scenario="clean") for r in rows if r["tape"] == 17]
    _, paired, stability = summarize(rows + other, draws=100)
    clean, noisy = paired
    assert clean["losses"] == 3 and clean["tapes"] == 1 and clean["delta_loss"] == -1
    assert noisy["ties"] == 3 and noisy["tapes"] == 2
    assert noisy["loss_lo"] == noisy["delta_loss"] == noisy["loss_hi"] == 0
    assert stability[1]["wins"] == stability[1]["losses"] == 2


@pytest.mark.parametrize("target, undefined", [(True, "fpr"), (False, "fnr")])
def test_missing_class_has_undefined_error_rate(target, undefined):
    rows = [dict(r, task="other", target=np.bool_(target)) for r in _rows()]
    summary, _, _ = summarize(rows + list(_rows()), draws=10)
    assert len(summary) == 4
    assert all((r[undefined] is None) == (r["task"] == "other") for r in summary)


def test_csv_order_reproducible_and_existing_files_preserved(tmp_path):
    first, second = tmp_path / "one", tmp_path / "two"
    report(_rows(), first, draws=100)
    shuffled = list(_rows())
    np.random.default_rng(7).shuffle(shuffled)
    report(iter(shuffled), second, draws=100)
    for name in ("summary.csv", "paired.csv", "stability.csv"):
        content = (first / name).read_bytes()
        assert content == (second / name).read_bytes()
        assert content.startswith(b"split,task,scenario,") and b"\r" not in content
    (first / "summary.csv").unlink()
    with pytest.raises(FileExistsError):
        report(_rows(), first, draws=100)
    assert not (first / "summary.csv").exists()


def test_reject_incomplete_or_inconsistent_pairs():
    rows = list(_rows())
    other = [dict(r, task="other") for r in rows]
    for bad in ([], rows[:-1], rows + rows[:1], [r for r in rows if r["policy"] != "rl"],
                rows + [r for r in other if r["tape"] == 17],
                rows + [r for r in other if r["vessel"] != "b"],
                rows + [r for r in other if r["seed"] == 1],
                rows + [r for r in other if r["policy"] == "rl"],
                [dict(r, scenario="clean", target=False) for r in rows] + rows):
        with pytest.raises(ValueError):
            summarize(bad, draws=10)


def test_reject_invalid_records_and_draws():
    rows = list(_rows())
    for edit in (dict(loss=float("nan")), dict(loss=-1), dict(loss=float("inf")), dict(tick=6),
                 dict(queries=0, failures=1), dict(target=1), dict(alert="False"), dict(seed=True)):
        with pytest.raises(ValueError):
            summarize([dict(rows[0], **edit)] + rows[1:], draws=10)
    with pytest.raises(ValueError):
        summarize([{}])
    with pytest.raises(ValueError):
        summarize(_rows(), draws=0)
