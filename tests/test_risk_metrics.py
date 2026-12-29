"""Audit class-conditional vessel contrasts and simultaneous run wins."""
from itertools import product

import numpy as np
import pytest

from src.agent_rl.stream.metrics import summarize as previous
from src.agent_rl.stream.risk_metrics import report, summarize


def _rows():
    for seed, tape, policy, vessel in product((0, 1), (17, 29), ("risk_voi", "rl"), "abc"):
        baseline = policy == "rl"
        call = baseline and seed == 0
        positive = vessel == "a"
        yield dict(split="winter", task="slow", scenario="nominal", policy=policy,
                   seed=seed, tape=tape, vessel=vessel, target=positive,
                   alert=(positive and tape == 29 or vessel == "b") if baseline else positive,
                   tick=2, queries=int(call), failures=0, waste=int(call and tape == 17),
                   loss=(2 if seed == 0 else 0) if baseline else 1)


def test_average_before_vessel_resampling_and_run_intersection():
    summary, [pair], [runs] = summarize(_rows(), draws=500)
    # Per-vessel seed effects cancel before interval estimation.
    assert pair["policy"] == "risk_voi" and pair["baseline"] == "rl"
    for name, expected in dict(loss=0, fnr=0.5, queries=0.5, waste=0.25).items():
        assert pair["delta_" + name] == pair[name + "_lo"] == pair[name + "_hi"] == expected
    # Negative vessels b and c have baseline-only false positive differences +1, 0.
    assert (pair["delta_fpr"], pair["fpr_lo"], pair["fpr_hi"]) == (0.5, 0, 1)
    assert (runs["runs"], runs["loss_wins"], runs["fnr_wins"], runs["queries_wins"]) == (4, 2, 2, 2)
    assert (runs["waste_wins"], runs["joint_wins"], runs["min_delta"], runs["max_delta"]) == (1, 1, -1, 1)
    old = previous(_rows(), draws=10)[0]
    for row, ref in zip(summary, old, strict=True):
        assert row == dict(**ref, waste=0.25 if ref["policy"] == "rl" else 0)


@pytest.mark.parametrize("target, metric", [(True, "fpr"), (False, "fnr")])
def test_absent_class(target, metric):
    summary, [pair], [runs] = summarize((dict(r, target=target) for r in _rows()), draws=10)
    assert all(s[metric] is None for s in summary)
    assert pair["delta_" + metric] is pair[metric + "_lo"] is pair[metric + "_hi"] is None
    if not target:
        assert runs["fnr_wins"] is runs["joint_wins"] is None


def test_different_tapes_per_scenario_and_output_order(tmp_path):
    rows = list(_rows())
    rows += [dict(r, scenario="stress", policy="sl" if r["policy"] == "rl" else r["policy"])
             for r in rows if r["tape"] == 17]
    rows = [dict(r, policy="sl") if r["policy"] == "rl" else r for r in rows]
    report(iter(rows), tmp_path / "ordered", draws=50)
    np.random.default_rng(8).shuffle(rows)
    report(iter(rows), tmp_path / "random", draws=50)
    for name in ("summary.csv", "paired.csv", "stability.csv"):
        assert (tmp_path / "ordered" / name).read_bytes() == (tmp_path / "random" / name).read_bytes()
    with pytest.raises(FileExistsError):
        report(rows, tmp_path / "ordered", draws=50)


def test_reject_unmatched_panels_and_invalid_waste():
    rows = list(_rows())
    shifted = [dict(r, task="sparse", scenario="outage") for r in rows]
    for bad in ([], rows[:-1], rows + rows[:1], rows + shifted,
                [r for r in rows if r["policy"] != "risk_voi"],
                [r for r in rows if r["seed"] == 1 or r["tape"] == 17]):
        with pytest.raises(ValueError):
            summarize(bad, draws=10)
    for value in (-1, 0.0, True, 1, None):
        with pytest.raises(ValueError):
            summarize([dict(rows[0], waste=value)] + rows[1:], draws=10)
    with pytest.raises(ValueError):
        summarize(rows, draws=0)
