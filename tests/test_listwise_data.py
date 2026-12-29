"""Synthetic reconstruction and isolation checks. No source downloads."""
from hashlib import sha256
from types import SimpleNamespace

import pytest

from src.agent_rl import listwise
from src.agent_rl.listwise import data


def _rows(ids):
    return [(v, "N28W092", 7 + v % 131, "3" * 80, "gulf") for v in ids]


def test_dates_and_original_sampling_rule(tmp_path):
    assert data.TRAIN == data.prior.TRAIN
    assert data.VALID == ("2026-05-22", "2026-05-24")
    assert data.DEV == data.TRAIN + data.VALID
    assert data.DAYS == ("2026-05-25", "2026-05-26", "2026-05-29",
                         "2026-05-31", "2026-06-02", "2026-06-04")
    assert set(data.SHA).isdisjoint(data.prior.SHA)
    ids = range(300000000, 300001250)
    for day, cap in ((data.VALID[0], 900), (data.DAYS[0], 1200)):
        chosen, meta = data.panel(_rows(reversed(ids)), day, set(), set(), tmp_path)
        order = sorted(ids, key=lambda v: sha256(f"preference-v1:{day}:{v}".encode()).digest())
        assert chosen == set(order[:cap]) and meta["selected"] == cap
    with pytest.raises(ValueError, match="Too few"):
        data.panel(_rows(ids[:79]), data.DAYS[1], set(), set(), tmp_path)
    with pytest.raises(ValueError, match="Duplicate"):
        data.panel(_rows([*ids, ids[0]]), data.DAYS[1], set(), set(), tmp_path)


def test_reconstructs_ids_with_historical_overlap_and_checks_archive(tmp_path, monkeypatch):
    prior = data.prior
    scratch, first, archive = tmp_path / "raw", tmp_path / "first", tmp_path / "prior/cases"
    for directory in (scratch, first, archive):
        directory.mkdir(parents=True)
    monkeypatch.setattr(data, "PREVIOUS_IDS", 4)
    monkeypatch.setattr(prior.prior, "DATA", first)
    monkeypatch.setattr(prior, "DATA", archive)
    monkeypatch.setattr(prior, "PREVIOUS_IDS", 2)
    monkeypatch.setattr(prior, "DEV", ("train",))
    monkeypatch.setattr(prior, "DAYS", ("test",))
    monkeypatch.setattr(prior, "SHA", {"train": "", "test": ""})
    monkeypatch.setattr(prior, "archived", lambda: {"old": "digest"})
    monkeypatch.setattr(prior.prior, "recover", lambda *_: ({1, 2}, {"old": "digest"}))
    data._write(first / "ids", [1, 2])
    monkeypatch.setattr(prior, "EXCLUSION_SHA256", data.digest(first / "ids"))
    data._write(first / "dev.json", dict(previous_ids=2, exclusion_sha256=prior.EXCLUSION_SHA256))
    data._write(first / "development", [1, 3])
    data._write(archive.parent / "lock.json", {})
    for name in ("train", "test"):
        (archive / f"{name}.csv").write_text(name)
    train = dict(historical_overlap=1, csv_sha256=data.digest(archive / "train.csv"))
    test = dict(historical_overlap=0, csv_sha256=data.digest(archive / "test.csv"))
    data._write(archive / "dev.json", dict(verified_previous=prior.archived(), previous_ids=2,
                                          development_sha256=data.digest(first / "development"),
                                          exclusion_sha256=prior.EXCLUSION_SHA256,
                                          distinct_panel_ids=2, panels={"train": train}))
    data._write(archive / "blind.json", dict(excluded_ids=3, distinct_panel_ids=1, panels={"test": test},
                                            dev_sha256=data.digest(archive / "dev.json"),
                                            lock_sha256=data.digest(archive.parent / "lock.json")))

    def select(folder, output, days, seen, mirror):
        if days == prior.DEV:
            assert seen == {1, 2}
            return {1, 3}, {"train": train}
        assert days == prior.DAYS and seen == {1, 2, 3}
        return {4}, {"test": test}

    monkeypatch.setattr(prior, "_select", select)
    assert data.recover(scratch) == ({1, 2, 3, 4}, data.archived())
    monkeypatch.setattr(prior.prior, "recover", lambda *_: pytest.fail("Cache was not reused"))
    train["historical_overlap"] = 0
    with pytest.raises(ValueError, match="overlap"):
        data.recover(scratch)
    train["historical_overlap"] = 1
    (archive / "test.csv").write_text("changed")
    with pytest.raises(ValueError, match="panel"):
        data.recover(scratch)
    (scratch / prior.EXCLUSIONS).write_text("[]")
    with pytest.raises(ValueError, match="historical exclusions"):
        data.recover(scratch)


@pytest.fixture
def staged(tmp_path, monkeypatch):
    scratch, output, archive = tmp_path / "raw", tmp_path / "public/cases", tmp_path / "old"
    archive.mkdir()
    data._write(archive / "dev.json", {"panels": {day: {"selected": 1} for day in data.REUSED}})
    monkeypatch.setattr(data, "PREVIOUS_IDS", 2)
    monkeypatch.setattr(data.prior, "DATA", archive)
    monkeypatch.setattr(data.prior, "load", lambda day, folder: [day] if folder == archive else [])
    monkeypatch.setattr(data, "archived", lambda: {"old": "digest"})
    monkeypatch.setattr(data, "recover", lambda *_: ({1, 2}, data.archived()))
    calls = []

    def synthetic(folder, day, mirror):
        calls.append(day)
        index = tuple(data.SHA).index(day)
        start = 300000000 + index * 100
        # Re-offer a historical ship, the first new validation ship, and
        # the first blind ship on every subsequent date.
        ids = {1, 300000000, *range(start, start + 80)}
        if index:
            ids.add(300000100)
        return _rows(ids)

    monkeypatch.setattr(data, "_candidates", synthetic)
    benchmark = SimpleNamespace(TASKS=("slow",), SEEDS=(5,),
                                read_lock=lambda folder: None,
                                protocol=lambda root: {"dev_sha256": data.digest(root / "cases/dev.json")})
    monkeypatch.setattr(listwise, "benchmark", benchmark, raising=False)
    data.prepare(scratch, output, "dev")
    assert calls == [data.VALID[0]]
    return scratch, output, calls


def _lock(output):
    data._write(output.parent / "lock.json",
                dict(dev_sha256=data.digest(output / "dev.json"), fits=[dict(task="slow", seed=5)]))


def test_reuse_and_disjoint_blind_panels(staged):
    scratch, output, calls = staged
    assert all(data.load(day, output) == [day] for day in data.REUSED)
    assert len(data.load(data.VALID[0], output)) == 80
    assert len(list(output.glob("*.csv"))) == 1
    assert len(data._read(scratch / data.EXCLUSIONS)) == 82
    with pytest.raises(FileNotFoundError):
        data.prepare(scratch, output, "blind")
    assert calls == [data.VALID[0]]
    _lock(output)
    data.prepare(scratch, output, "blind")
    assert tuple(calls) == tuple(data.SHA)
    assert len(list(output.glob("*.csv"))) == 7
    report = data._read(output / "blind.json")
    assert report["distinct_panel_ids"] == 480 and report["excluded_ids"] == 82
    assert report["lock_sha256"] == data.digest(output.parent / "lock.json")
    for i, day in enumerate(data.DAYS):
        info = report["panels"][day]
        assert len(data.load(day, output)) == 80
        assert info["excluded_development"] == 2 and info["excluded_previous_days"] == int(i > 0)
        assert info["historical_overlap"] == 0
    with pytest.raises(FileExistsError):
        data.prepare(scratch, output, "blind")


@pytest.mark.parametrize("damage", ["fits", "private", "roster", "dev"])
def test_rejects_changed_inputs_before_blind_reads(staged, damage):
    scratch, output, calls = staged
    if damage == "fits":
        data._write(output.parent / "lock.json", dict(dev_sha256=data.digest(output / "dev.json")))
    else:
        _lock(output)
        path = {"private": scratch / data.EXCLUSIONS, "dev": output / "dev.json",
                "roster": output / f"{data.VALID[0]}.csv"}[damage]
        path.write_text("{}")
    with pytest.raises(ValueError):
        data.prepare(scratch, output, "blind")
    assert calls == [data.VALID[0]] and not (output / "blind.json").exists()
