"""Verify fitted policies, hidden labels, calibration and matching on tiny panels."""
from types import SimpleNamespace

import pytest

from src.agent_rl.concurrent.data import Record
from src.agent_rl.deadline.policy import Choice
from src.agent_rl.listwise import benchmark as b, data, train
from src.agent_rl.preference import desk


def _group():
    return [Record(str(i), "N28W088", 7 + i // 4,
                   "3" * 60 + ("." if i % 2 else "0") * 20) for i in range(96)]


def _worker(signals, paid):
    tick = len(signals) - 1
    legal = len(paid) < 2 and (not paid or paid[-1][0] != tick)
    stop = "A" if paid else "C"
    return Choice("W" if tick < 4 else stop, stop, 1., 10. if legal else None, None)


def test_calibration_matches_validation_share_then_utility():
    rows = [dict(parameter=k, active=p, score=v) for k, p, v in
            [(0., .91, .13), (.5, .76, .16), (1.5, .72, .15)]]
    assert train.select(rows, match=True) == 2
    assert train.select(rows, match=False) == 0
    outside = [dict(r, active=r["active"] - .6) for r in rows]
    assert train.select(outside, match=True) == 0


@pytest.fixture
def tiny(monkeypatch, tmp_path):
    monkeypatch.setattr(b, "TASKS", ("slow",))
    monkeypatch.setattr(b, "SEEDS", (11,))
    monkeypatch.setattr(b, "TAPES", (29,))
    monkeypatch.setattr(b, "DRAWS", 30)
    monkeypatch.setattr(desk, "PROFILES", {"tight": (4, 4)})
    monkeypatch.setattr(data, "TRAIN", data.TRAIN[:1])
    monkeypatch.setattr(data, "DAYS", data.DAYS[:1])
    monkeypatch.setattr(b, "_check_dev", lambda _: None)
    monkeypatch.setattr(b, "protocol", lambda folder: dict(trial=1))
    calls = []

    def read(d, folder):
        calls.append(d)
        return _group()

    monkeypatch.setattr(data, "load", read)
    parent = {("slow", 11): (None, {"tight": SimpleNamespace(act=_worker)})}
    return tmp_path, parent, calls


def test_smoke_does_not_touch_blind_days(tiny):
    folder, parent, calls = tiny
    b.run(folder / "smoke", folder=folder, parent=parent, smoke=True)
    assert set(calls) == set(data.TRAIN + data.VALID)
    assert not (folder / "lock.json").exists()
    with pytest.raises(FileExistsError):
        b.run(folder / "smoke", folder=folder, parent=parent, smoke=True)


def test_restore_keeps_scores_and_gate_fixed_and_rejects_drift(tiny):
    folder, parent, calls = tiny
    b.freeze(folder, parent=parent)
    assert set(calls) == set(data.TRAIN + data.VALID)
    payload = b.read_lock(folder)["slow", 11]["tight"]
    policies = train.restore(payload, _worker)
    for name in ("listwise", "rank_sl"):
        assert policies[name][0] is policies[name + "_stop"][0]
        assert policies[name][1] is None
        assert policies[name + "_stop"][1] is policies["local_stop"][1]
    cases = folder / "cases"
    cases.mkdir()
    data._write(cases / "dev.json", {})
    stamp = data.digest(cases / "dev.json")
    data._write(cases / "blind.json", dict(dev_sha256=stamp, lock_sha256=data.digest(folder / "lock.json")))
    b.run(folder / "full", folder=folder, parent=parent)
    assert calls[-1] in data.DAYS
    panel = data._read(folder / "full/report.json")["panels"][0]
    assert set(panel["summary"]) == set(train.POLICIES)
    assert {s["queries"] for s in panel["summary"].values()} == {6 / 96}
    b._file(folder, "slow", 11).write_text("{}", encoding="utf-8")
    calls.clear()
    with pytest.raises(ValueError, match="weights"):
        b.run(folder / "damaged", folder=folder, parent=parent)
    assert not calls
