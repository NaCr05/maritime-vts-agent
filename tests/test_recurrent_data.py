"""Verify chronological identity accounting and the boundary before holdout extraction."""
from dataclasses import replace
from datetime import date
from types import SimpleNamespace
import shutil

import pytest

from src.agent_rl import recurrent
from src.agent_rl.asymmetric import data as prior, forward
from src.agent_rl.exchange import source
from src.agent_rl.recurrent import data


def test_new_weekdays_after_previous_study():
    archive = set(prior.archived()) | set(prior.DAYS) | set(forward.DAYS)
    archive.update(prior.fleet.DAYS)
    archive.update(source.PINS)
    archive.update(source.REJECTED)
    archive.update(prior._read(prior.prior.DATA.parent / "screened.json"))
    for dates in prior.DATES.values():
        archive.update(dates)
    assert set(data.DAYS).isdisjoint(archive)
    assert max(data.HISTORY) < min(data.DAYS)
    assert data.DAYS == tuple(sorted(data.SHA)) and len(data.DAYS) == 7
    assert all(date.fromisoformat(d).weekday() < 5 for d in data.DAYS)


def test_training_masks_align_to_id_order_and_never_filter_background():
    dev = data._check_dev(data.DATA)
    masks = data._read(data.DATA / data.MASKS)
    counts = []
    for day in data.TRAIN:
        rows = data.load(day)
        assert [replace(r, scored=True) for r in rows] == data.parent.load(day)
        assert "".join(str(int(r.scored)) for r in sorted(rows, key=lambda r: r.case_id)) == masks[day]
        counts.append(sum(r.scored for r in rows))
    assert counts == [5862, 2759, 1938, 1382, 1207, 1251]
    assert dev["train_seen"] == sum(counts) == 14399
    for d in data.VALID:
        assert data.load(d) == data.parent.load(d)
    assert dev["distinct_ids"] == 26181
    with pytest.raises(ValueError, match="Unknown"):
        data.load(data.parent.DAYS[-1])


def candidates(*ids):
    return [(v, "N28W092", 7 + v % 131, "3" * 10 + "." * 70, "gulf") for v in ids]


def test_order_and_overlap_do_not_affect_traffic():
    day = data.TRAIN[2]
    rows = candidates(10, 20, 30, 40)
    bits = data._mask(rows, day, set())
    assert bits == "1111"
    seen = {10, 20, 30}
    x = data._mask(rows, day, seen)
    assert x == data._mask(rows[::-1], day, seen)
    assert x.count("1") == 1


def test_public_panel_keeps_repeated_identities(tmp_path):
    d = data.DAYS[0]
    before, after = tmp_path / "before", tmp_path / "after"
    before.mkdir()
    after.mkdir()
    rows = candidates(*range(180))
    ids, a = data.panel(rows, d, set(), before)
    repeated = set(range(140))
    other, b = data.panel(rows[::-1], d, repeated, after)
    assert ids == other == set(range(180))
    x = data.read_panel(before / f"{d}.csv", d, a)
    y = data.read_panel(after / f"{d}.csv", d, b)
    assert x == [replace(r, scored=True) for r in y]
    assert b["scored"] == 40 and b["repeats"] == 140
    assert sum(r.scored for r in y) == 40
    with pytest.raises(ValueError, match="duplicate"):
        data.panel(candidates(11, 11), d, set(), tmp_path)


@pytest.mark.parametrize("bad", ["duplicate", "unsorted", "length", "checksum"])
def test_private_ids_fail_closed(tmp_path, bad):
    path = tmp_path / "ids"
    data._write(path, {"duplicate": [2, 2], "unsorted": [7, 1], "length": [1],
                       "checksum": [2, 7]}[bad])
    stamp = data.digest(path) if bad != "checksum" else "0" * 64
    with pytest.raises(ValueError):
        data._read_ids(path, stamp, 2)


@pytest.fixture
def study(tmp_path, monkeypatch):
    scratch, folder = tmp_path / "scratch", tmp_path / "study/cases"
    folder.mkdir(parents=True)
    for name in ("dev.json", data.MASKS):
        shutil.copyfile(data.DATA / name, folder / name)
    monkeypatch.setattr(data.parent, "load", lambda day: [])
    monkeypatch.setattr(data, "_history", lambda *args: set(range(26181)))
    calls = []

    def acquire(_, d, mirror):
        calls.append(d)
        return candidates(12, 27000, 28000 + data.DAYS.index(d))

    monkeypatch.setattr(data, "_candidates", acquire)
    monkeypatch.setattr(recurrent, "benchmark", SimpleNamespace(read_lock=lambda _: calls.append("lock")),
                        raising=False)
    return scratch, folder, calls


def test_lock_before_first_decode_and_sequential_mask(study):
    scratch, folder, calls = study
    lock = folder.parent / "lock.json"
    data._write(lock, {"dev_sha256": data.digest(folder / "dev.json")})
    data.prepare(scratch, folder, "blind")
    assert calls == ["lock", *data.DAYS]
    assert [sum(r.scored for r in data.load(d, folder)) for d in data.DAYS] == [2, 1, 1, 1, 1, 1, 1]
    assert all(len(data.load(d, folder)) == 3 for d in data.DAYS)
    with pytest.raises(FileExistsError):
        data.prepare(scratch, folder, "blind")
    lock.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="cohort"):
        data.load(data.DAYS[0], folder)


@pytest.mark.parametrize("damage", ["stamp", "mask", "lock", "freeze"])
def test_invalid_freeze_never_decodes(study, damage, monkeypatch):
    scratch, folder, calls = study
    if damage != "lock":
        stamp = data.digest(folder / "dev.json")
        data._write(folder.parent / "lock.json", {"dev_sha256": "" if damage == "stamp" else stamp})
    if damage == "mask":
        (folder / data.MASKS).write_text("{}", encoding="utf-8")
    if damage == "freeze":
        def broken(_):
            raise ValueError("Changed weights")
        monkeypatch.setattr(recurrent.benchmark, "read_lock", broken)
    with pytest.raises((ValueError, FileNotFoundError)):
        data.prepare(scratch, folder, "blind")
    assert calls == []
    assert not list(folder.glob("*.csv"))


def test_private_storage_stays_outside_public_cases(tmp_path):
    with pytest.raises(ValueError):
        data.prepare(tmp_path / "cases/private", tmp_path / "cases", "dev")
