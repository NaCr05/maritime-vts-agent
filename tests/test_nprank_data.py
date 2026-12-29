"""Synthetic chronology, verified-prefix extensions and private resumption."""
import json
from types import SimpleNamespace

import pytest

from src.agent_rl.nprank import benchmark, data

source, ingest = data.source, data.ingest


@pytest.fixture
def study(tmp_path, monkeypatch):
    output, scratch = tmp_path / "public/cases", tmp_path / "scratch"
    scratch.mkdir()
    output.parent.mkdir()
    data._write(output.parent / "lock.json", {})
    monkeypatch.setattr(benchmark, "read_lock", lambda root: data._read(root / "lock.json"))
    monkeypatch.setattr(data.history, "load", lambda root: {300000000})
    monkeypatch.setattr(data.history, "manifest", lambda: {"distinct_ids": 1})
    monkeypatch.setattr(source, "BLOCK", 8)
    state = SimpleNamespace(prefixes=[], decoded=[], fail=set(), missing=set(), corrupt=set())

    def block(sources, day, count, *, cache_only=False):
        assert sources == tmp_path / "blocks" and cache_only
        key = day, count
        state.prefixes.append(key)
        if key in state.missing:
            raise FileNotFoundError
        return bytes([1 + data.DAYS.index(day) + 10 * (key in state.corrupt)]) * count * source.BLOCK

    def candidates(raw, day):
        key = day, len(raw) // source.BLOCK
        state.decoded.append(key)
        if key in state.fail:
            raise ingest.CoverageError("unstable")
        vessel = 300000000 + data.DAYS.index(day)
        rows = [(vessel + i, "N24W084", 7 + i, "3" * 80, "gulf") for i in range(2)]
        counts = [600] * (ingest.END - ingest.FIRST)
        audit = dict(first=60, stop=180, buffer=30, rows=sum(counts)+1, check_rows=sum(counts),
                     minute_vessels=counts, minute_rows=counts, check_minute_vessels=counts,
                     check_minute_rows=counts, added_minutes=0, removed_minutes=0, late_rows=0,
                     changed_rate=0., late_rate=0.)
        return rows, audit

    monkeypatch.setattr(source, "prefix", block)
    monkeypatch.setattr(ingest, "candidates", candidates)
    state.run = lambda: data.prepare(scratch, tmp_path / "blocks", output, cache_only=True)
    state.output, state.scratch = output, scratch
    return state


def test_window_scope_and_resume(study):
    first = data.DAYS[0]
    study.fail.add((first, 14))
    study.missing.add((first, 18))
    with pytest.raises(FileNotFoundError, match=f"Need {first} 18 blocks"):
        study.run()
    assert not study.output.exists()
    study.missing = {(data.DAYS[1], 14)}
    with pytest.raises(FileNotFoundError):
        study.run()
    study.missing.clear()
    audit = study.run()
    assert study.decoded[:2] == [(first, 14), (first, 18)]
    assert len(study.decoded) == len(data.DAYS) + 1
    assert audit["panels"][first]["failures"][0]["reason"] == "unstable"
    assert audit["panels"][first]["blocks"] == 18
    assert audit["distinct_ids"] == len(data.DAYS) + 1
    for day in data.DAYS:
        rows = data.load(day, study.output)
        assert len(rows) == 2 and [r.scored for r in rows] == [False, True]
    assert {p.suffix for p in study.output.iterdir()} == {".csv", ".json"}
    with pytest.raises(FileExistsError):
        study.run()


@pytest.mark.parametrize("change", ["lock", "checkpoint", "archive"])
def test_fail_closed_on_resume(study, change):
    study.missing.add((data.DAYS[1], 14))
    with pytest.raises(FileNotFoundError):
        study.run()
    if change == "lock":
        (study.output.parent / "lock.json").write_text('{"edited":true}', encoding="utf-8")
    elif change == "checkpoint":
        f = study.scratch / data.PROGRESS / f"{data.DAYS[0]}.json"
        old = json.loads(f.read_text(encoding="utf-8"))
        old["data"] += " "
        f.write_text(json.dumps(old), encoding="utf-8")
    else:
        study.corrupt.add((data.DAYS[0], 14))
    with pytest.raises(ValueError):
        study.run()
    assert len(study.decoded) == 1 and not study.output.exists()


def test_rejected_prefix_cannot_change_on_extension(study):
    day = data.DAYS[0]
    study.fail.add((day, 14))
    study.corrupt.add((day, 18))
    with pytest.raises(ValueError, match="rejected prefix"):
        study.run()
    assert study.decoded == [(day, 14)] and not study.output.exists()


def test_coverage_exhaustion_never_drops_a_day(study):
    study.fail.update((data.DAYS[0], n) for n in source.COUNTS)
    with pytest.raises(ingest.CoverageError, match="Exhausted"):
        study.run()
    assert not study.output.exists() and len(study.decoded) == len(source.COUNTS)


@pytest.mark.parametrize("damage", ["coverage", "source", "mask", "windows"])
def test_manifest_and_public_window_checks(study, damage):
    report = study.run()
    day = data.DAYS[-1]
    p = report["panels"][day]
    if damage == "coverage":
        p["coverage"]["late_rows"] += 1
    elif damage == "source":
        report["pins"][day][1] += 1
    elif damage == "mask":
        p["scored"] += 1
    else:
        (study.output / f"{day}.csv").write_text("", encoding="utf-8")
    (study.output / "blind.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError):
        data.load(day, study.output)


@pytest.mark.parametrize("damage", ["private", "freeze"])
def test_no_raw_open_before_provenance(study, damage, monkeypatch):
    def reject(*_):
        raise ValueError("mismatch")
    if damage == "private":
        monkeypatch.setattr(data.history, "load", reject)
    else:
        monkeypatch.setattr(benchmark, "read_lock", reject)
    with pytest.raises(ValueError, match="mismatch"):
        study.run()
    assert not study.prefixes
