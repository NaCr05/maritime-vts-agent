"""Synthetic four-archive reconstruction without opening any downloaded Parquet."""
import json

import pytest

from src.agent_rl.credit import data

START = 200000000
N = 64


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    deadline = data.prior
    cv = deadline.prior
    old, world = cv.concurrent, cv.world
    sources = {**old.SHA, **world.SHA, **cv.SHA, **deadline.SHA, **data.SHA}
    directories = (old, world, cv, deadline, data)
    for i, module in enumerate(directories):
        root = tmp_path / f"archive{i}"
        root.mkdir()
        monkeypatch.setattr(module, "DATA", root)
        monkeypatch.setattr(module, "MIN_CASES", 2)
        if i:
            monkeypatch.setattr(module, "LIMIT", 2)
    monkeypatch.setattr(old, "LIMITS", dict.fromkeys(world.PREVIOUS, 2))
    monkeypatch.setattr(cv, "PREVIOUS_IDS", 28)
    monkeypatch.setattr(deadline, "PREVIOUS_IDS", 38)
    monkeypatch.setattr(data, "PREVIOUS_IDS", 48)

    # A unique arrival tick identifies each synthetic vessel after anonymization.
    records = [(START + i, "N32W076", 7 + i, "3" * 80) for i in range(N)]
    seen = set()
    for day in data.PREVIOUS:
        owner = next(m for m in directories if day in m.SHA)
        chosen, _ = owner.panel(records, day, set(), seen, owner.DATA)
        seen.update(chosen)
    opened = []

    def fake_cleaned(folder, source, days):
        day, = days
        assert source["files"][f"ais-{day}.parquet"] == sources[day]
        if day in data.DAYS:
            assert "hf-mirror.com" in source["base"]
        opened.append(day)
        return records

    for module in (world, cv, deadline):
        monkeypatch.setattr(module, "cleaned", fake_cleaned)
        monkeypatch.setattr(module, "daily", lambda frame, day: iter(frame))
    return tmp_path / "scratch", data.DATA, opened, seen


def freeze(output):
    stamp = data.digest(output / "dev.json")
    (output.parent / "lock.json").write_text(json.dumps(dict(dev_sha256=stamp)), encoding="utf-8")
    return stamp


def test_rebuild_all_archives_before_opening_new_days(experiment):
    scratch, output, opened, excluded = experiment
    data.prepare(scratch, output, "dev")
    assert opened == list(data.PREVIOUS) and len(opened) == 24
    assert {p.name for p in output.iterdir()} == {"dev.json"}
    dev = json.loads((output / "dev.json").read_text(encoding="utf-8"))
    assert dev["verified_previous"] == data.archived()
    assert dev["previous_ids"] == len(excluded) == 48
    assert json.loads((scratch / data.EXCLUSIONS).read_text(encoding="utf-8")) == sorted(excluded)
    stamp = freeze(output)
    data.prepare(scratch, output, "blind", mirror=True)
    assert opened == list((*data.PREVIOUS, *data.DAYS))
    audit = json.loads((output / "blind.json").read_text(encoding="utf-8"))
    assert audit["dev_sha256"] == stamp
    ids = [START + r.arrival - 7 for d in data.DAYS for r in data.load(d, output)]
    assert not excluded.intersection(ids)
    assert len(ids) == len(set(ids)) == audit["distinct_panel_ids"] == 10
    for index, day in enumerate(data.DAYS):
        assert audit["panels"][day]["available"] == N - 48 - 2 * index
    with pytest.raises(FileExistsError):
        data.prepare(scratch, output, "blind")


def test_changed_prior_roster_aborts_before_export(experiment):
    scratch, output, opened, _ = experiment
    path = data.prior.DATA / f"{data.prior.DAYS[-1]}.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Historical"):
        data.prepare(scratch, output, "dev")
    assert opened == list(data.PREVIOUS)
    assert not (scratch / data.EXCLUSIONS).exists() and not list(output.iterdir())


def test_no_holdout_read_on_missing_lock_or_modified_exclusions(experiment):
    scratch, output, opened, _ = experiment
    data.prepare(scratch, output, "dev")
    with pytest.raises(FileNotFoundError):
        data.prepare(scratch, output, "blind")
    (output.parent / "lock.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="freeze"):
        data.prepare(scratch, output, "blind")
    freeze(output)
    ids = scratch / data.EXCLUSIONS
    ids.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="exclusions"):
        data.prepare(scratch, output, "blind")
    assert opened == list(data.PREVIOUS)


def test_reject_changed_panel_even_after_checksum_refresh(experiment):
    scratch, output, _, _ = experiment
    data.prepare(scratch, output, "dev")
    freeze(output)
    data.prepare(scratch, output, "blind", mirror=True)
    day = data.DAYS[0]
    path = output / f"{day}.csv"
    header, first, _ = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(header + first + first)
    with pytest.raises(ValueError, match="checksum"):
        data.load(day, output)
    manifest = output / "blind.json"
    audit = json.loads(manifest.read_text(encoding="utf-8"))
    audit["panels"][day]["csv_sha256"] = data.digest(path)
    manifest.write_text(json.dumps(audit), encoding="utf-8")
    with pytest.raises(ValueError, match="repeated"):
        data.load(day, output)
    with pytest.raises(ValueError, match="Unknown"):
        data.load(data.PREVIOUS[0], output)


def test_insufficient_candidates_cannot_create_csv(experiment):
    _, output, _, _ = experiment
    with pytest.raises(ValueError, match="Too few"):
        data.panel([(START, "N32W076", 7, "3" * 80)], data.DAYS[0], set(), set(), output)
    assert not list(output.iterdir())


def test_credit_dates_disjoint_from_legacy_evaluations():
    # Older stream and fleet dates are outside the four concurrent manifests.
    others = {"2026-06-17", "2026-06-18", "2026-06-19",
              "2026-06-23", "2026-06-26", "2026-06-29"}
    assert len(set(data.PREVIOUS)) == 24 and data.PREVIOUS_IDS == 28611
    assert data.DAYS == tuple(sorted(data.DAYS)) and len(data.DAYS) == 5
    assert not set(data.DAYS).intersection(others.union(data.PREVIOUS))
