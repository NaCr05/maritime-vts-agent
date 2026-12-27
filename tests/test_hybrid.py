"""Routing is fitted on other ships. A test action spends real simulated credit."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.agent_rl.hybrid import __main__ as cli
from src.agent_rl.hybrid import analysis, benchmark, long, metrics, short
from src.agent_rl.hybrid.routing import ANCHOR, FQ, Q, SL, Router
from src.agent_rl.multitool.data import split_tasks
from src.agent_rl.multitool.env import Call, Case, Question


def _tasks():
    return tuple(Case((i,), "2019-01", Question(kind, (4,) * 6),
                      (i, 0, 4, 1, 3, 5)) for i in range(12) for kind in ("anomaly", "voyage"))


def test_gate_requires_support_margin_and_uses_all_tied_neighbors():
    row = ([0.0], {ANCHOR: 0.0, SL: 0.01, FQ: 0.2, Q: -0.1})
    assert Router((row,) * 9).select([0.0], (SL, FQ, Q)) == ANCHOR
    assert Router((row,) * 10).select([0.0], (SL,)) == ANCHOR
    assert Router((row,) * 10).select([0.0], (SL, FQ, Q)) == FQ
    opposite = ([0.0], {ANCHOR: 0.0, SL: 0.2, FQ: -0.2, Q: 0.0})
    assert Router((row,) * 20 + (opposite,) * 20).select([0.0], (SL, FQ, Q)) == SL


def test_only_one_continuation_runs_and_no_rl_never_uses_q():
    case = _tasks()[2]
    gate = Router((([0.0], {ANCHOR: 0.0, SL: 0.1, FQ: 0.2, Q: 0.3}),) * 10)
    ran = []

    def policy(name, tool):
        def choose(state):
            ran.append((name, state.remaining))
            return Call(tool, part=1)
        return choose

    experts = {k: policy(k, "speed_at_least_10") for k in (SL, FQ, Q)}
    experts[ANCHOR] = policy(ANCHOR, "speed_alerts")
    for name, expert in (("hybrid", Q), ("no_rl", SL)):
        ran.clear()
        t = short.play(case, 3, experts, name, gate)
        assert ran == [(ANCHOR, 3), (expert, 2)]
        assert t["decision"] == "yes" and t["reward"] == 0.96 and t["credits"] == 2


def test_inner_fit_and_gate_never_use_outer_test_ships(monkeypatch):
    fold = split_tasks(_tasks())[0]
    trained = []
    original = long.audits

    def spy(cases, *args):
        trained.append({x.vessels for x in cases})
        yield from original(cases, *args)

    monkeypatch.setattr(long, "audits", spy)
    long.fit_controller(fold, "anomaly", "repeat", 6, 17, 0.2, (1,), 3)
    outer = {x.vessels for x in fold.train}
    assert len(trained) == 7 and trained[-1] == outer
    for train, validation in zip(trained[0:6:2], trained[1:6:2]):
        assert train.isdisjoint(validation) and train | validation == outer


@pytest.mark.parametrize("kwargs", [dict(seeds=()), dict(seeds=(None,)), dict(tape_seed=True),
                                     dict(goals=("joint", "joint")), dict(splits=("future",)),
                                     dict(long_episodes=0), dict(failure=float("nan"))])
def test_config_rejects_incomplete_or_ambiguous_runs(kwargs):
    with pytest.raises(ValueError):
        benchmark.Config(**kwargs)


def test_reproduce_replay_and_detect_corruption(monkeypatch, tmp_path, capsys):
    tasks = _tasks()
    monkeypatch.setattr(cli, "AISQuery", lambda: SimpleNamespace(load=lambda: SimpleNamespace(loader=None)))
    monkeypatch.setattr(cli, "load_tasks", lambda: tasks)
    monkeypatch.setattr(benchmark, "load_tasks", lambda _: tasks)
    dest = tmp_path / "run"
    args = ["benchmark", "--goals", "repeat", "count", "joint", "staged", "--splits", "grouped",
            "--seeds", "0", "1", "--long-episodes", "3", "--output", str(dest)]
    cli.main(args)
    cli.main(["replay", str(dest)])
    config = benchmark.Config(**json.loads((dest / "config.json").read_text()))
    rows = [json.loads(line) for line in (dest / "traces.jsonl").read_text().splitlines()]
    assert len(rows) == 12 * 2 * (2 + 2 + 1 + 1)
    assert f"Verified {len(rows) * 10} traces" in capsys.readouterr().out
    assert (dest / "paired.csv").stat().st_size and (dest / "summary.csv").stat().st_size
    with pytest.raises(SystemExit):
        cli.main(args)
    assert len(analysis.compare(rows, draws=50)) == 2 * 8
    with pytest.raises(ValueError, match="Missing joint"):
        analysis.compare(rows[:-1])
    with pytest.raises(ValueError, match="Incomplete run"):
        benchmark.verify(rows[:-1], tasks, config)
    with pytest.raises(ValueError, match="Bad record"):
        benchmark.verify([*rows, rows[0]], tasks, config)
    for key in ("price", "remaining", "expert"):
        bad = deepcopy(rows[-1])
        bad["traces"]["hybrid"][0]["steps"][0][key] = None
        with pytest.raises(ValueError, match="Bad record"):
            benchmark.verify([bad], tasks, config)
    bad = deepcopy(rows[0])
    bad["traces"][Q].pop()
    with pytest.raises(ValueError, match="seed coverage"):
        benchmark.verify([bad], tasks, config)


def test_bootstrap_resamples_whole_vessel_groups():
    # Opposing changes within each vessel group cancel on every resample.
    delta = np.array([1, -1, -1, 1, 0], dtype=float)[:, None]
    a = metrics.bootstrap([1, 1, 2, 2, 2], delta, draws=200)
    assert np.array_equal(a, np.zeros((2, 1)))
    lo, hi = metrics.bootstrap([1, 2, 3, 4, 5], delta, draws=200)
    assert lo[0] < 0 < hi[0]
