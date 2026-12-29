"""No AIS access needed for policy fitting, comparison and lock checks here."""
from itertools import count
from types import SimpleNamespace

import pytest

from src.agent_rl.concurrent.data import Record
from src.agent_rl.deadline.policy import Choice
from src.agent_rl.preference import benchmark as b, data, desk, learning


def _fleet():
    return [Record(str(i), "N28W088", 7 + i // 3, "3" * 60 + ("." if i % 2 else "0") * 20)
            for i in range(90)]


def _worker(signals, paid):
    tick = len(signals) - 1
    legal = len(paid) < 2 and (not paid or paid[-1][0] != tick)
    stop = "A" if paid else "C"
    return Choice("W" if tick < 2 else stop, stop, 1., 10. if legal else None, None)


def test_fit_calibrate_restore_and_score_without_blind_access(monkeypatch, tmp_path):
    def read(day, folder):
        assert day in data.DEV
        return _fleet()

    monkeypatch.setattr(b, "TASKS", ("slow",))
    monkeypatch.setattr(b, "SEEDS", (23,))
    monkeypatch.setattr(desk, "PROFILES", {"medium": (6, 2)})
    monkeypatch.setattr(data, "load", read)
    simple = SimpleNamespace(clock=(lambda *a: SimpleNamespace(value=None),))
    ref = (simple,), {"medium": SimpleNamespace(act=_worker)}
    models = b._fit({("slow", 23): ref}, folder=tmp_path)
    stamp = b.stamps(models)[0]["profiles"]["medium"]
    assert stamp["pairs"] >= stamp["states"] > 0
    assert stamp["models"].keys() == set(learning.MODES)
    spec = dict(dev_sha256="example")
    cases = tmp_path / "cases"
    cases.mkdir()
    data._write(cases / "dev.json", dict(verified_previous={}, exclusion_sha256=data.EXCLUSION_SHA256))
    monkeypatch.setattr(b, "protocol", lambda folder: spec)
    monkeypatch.setattr(data, "archived", lambda: {})
    lock = tmp_path / "lock.json"
    b.save_lock(lock, tmp_path, spec, models)
    data._write(cases / "blind.json", dict(dev_sha256="example", lock_sha256=data.digest(lock)))
    fitted = b.verify(tmp_path, models)
    rows = b._batch(_fleet(), "test", "slow", "medium", 23, 53, fitted["slow", 23])
    assert tuple(r["policy"] for r in rows) == learning.POLICIES
    assert all(r["queries"] == 15 for r in rows)
    assert rows[-1]["changed"] == 0
    stamp["models"]["value"]["weights"][0] += 1
    with pytest.raises(ValueError, match="policy mismatch"):
        b.verify(tmp_path, models)


def test_smoke_uses_only_development_dates_and_refuses_overwrite(monkeypatch, tmp_path):
    accesses = []
    sentinel = {(t, b.SEEDS[0]): None for t in b.TASKS}
    monkeypatch.setattr(b, "_fit", lambda **kw: sentinel)
    monkeypatch.setattr(data, "load", lambda d, folder: accesses.append(d) or _fleet())
    sizes = count()

    def batch(records, d, t, p, seed, tape, model):
        assert len(records) == 45
        next(sizes)
        return [dict(day=d, task=t, profile=p, seed=seed, tape=tape, policy=n,
                     n=45, positive=10, miss=1, false_alarm=2, ticks=12, queries=4,
                     failures=1, loss=9., quota=4) for n in learning.POLICIES]

    monkeypatch.setattr(b, "_batch", batch)
    dest = tmp_path / "out"
    b.run(dest, smoke=True)
    assert tuple(accesses) == data.VALID and next(sizes) == 8
    with pytest.raises(FileExistsError):
        b.run(dest, smoke=True)
