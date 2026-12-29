"""Check risk constraints, frozen controls and tiny development-only replays."""
from itertools import product

import pytest

from src.agent_rl.asymmetric import benchmark as b, replay, stopping, train
from src.agent_rl.concurrent.data import Record
from src.agent_rl.deadline.policy import Choice
from src.agent_rl.preference import learning


def _grid():
    return [dict(clear=a, alert=c, days=[dict(miss=1, false_alarm=2, ticks=10, loss=6.) for _ in range(2)])
            for a, c in product(stopping.CLEAR, stopping.ALERT)]


@pytest.mark.parametrize("field", ["miss", "false_alarm", "ticks"])
def test_risky_gains_cannot_bypass_validation(field):
    grid = _grid()
    assert train.select(grid) == 0
    grid[2]["days"][0]["loss"] -= .1
    grid[3]["days"][0]["loss"] -= 1
    grid[3]["days"][0][field] += 1
    grid[3]["days"][1]["miss"] = 0
    assert train.select(grid) == 2
    with pytest.raises(ValueError):
        train.select(grid[1:])


def test_freeze_or_run_does_not_overwrite_existing_results(tmp_path):
    (tmp_path / "lock.json").write_text("{}")
    with pytest.raises(FileExistsError):
        b.freeze(tmp_path)
    with pytest.raises(FileExistsError):
        b.run(tmp_path)
    (tmp_path / "lock.json").write_text('{"fits": []}')
    with pytest.raises(ValueError, match="Changed study"):
        b.read_lock(tmp_path)


def _worker(signals, paid):
    tick = len(signals) - 1
    legal = len(paid) < 2 and (not paid or paid[-1][0] != tick)
    stop = "A" if paid else "C"
    return Choice("W" if tick < 4 else stop, stop, 1., 10. if legal else None, None)


def test_smoke_uses_development_only(monkeypatch, tmp_path):
    def fake(*args, **kwargs):
        rules = dict.fromkeys(train.POLICIES, (learning.greedy, None))
        return {(t, b.SEEDS[0], p): (_worker, rules)
                for t, p in product(b.TASKS, b.desk.PROFILES)}

    def group(day, directory):
        assert day in b.data.VALID
        return [Record(str(i), "N28W088", 7 + i // 4,
                       "3" * 60 + ("." if i % 2 else "0") * 20) for i in range(80)]

    monkeypatch.setattr(b, "schedulers", fake)
    monkeypatch.setattr(b.data, "load", group)
    folder = tmp_path / "smoke"
    b.run(folder, smoke=True)
    studies = b.data._read(folder / "report.json")["studies"]
    assert set(studies) == {"development"}
    assert set(studies["development"]) == set(replay.TRACKS)
    assert len(list(folder.glob("*.csv"))) == 12
    assert all(p["matched_groups"] == 2 for p in studies["development"]["matched"]["panels"])
