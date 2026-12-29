"""Validate the full-day split on synthetic AIS records, without network access."""
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.agent_rl import preference
from src.agent_rl.preference import data, ingest


DAY = data.TRAIN[0]
VESSEL = 300000000


def _row(minute, vessel=VESSEL, *, speed=2., lat=30., lon=-91., second=0):
    timestamp = pd.Timestamp(DAY) + pd.Timedelta(minutes=minute, seconds=second)
    return dict(mmsi=vessel, base_date_time=timestamp, latitude=lat, longitude=lon, sog=speed)


def test_causal_admission_and_full_utc_horizon(monkeypatch):
    starts = {ingest._start(DAY, v) for v in range(VESSEL, VESSEL + 2000)}
    assert starts == set(range(6, 124))
    monkeypatch.setattr(ingest, "_start", lambda day, v: 7)
    rows = [_row(i) for i in range(60, 70)]  # before the predetermined screening tick
    rows.extend(_row(i, speed=1.9) for i in range(70, 80))
    rows.extend(_row(i) for i in range(80, 83))  # too few observed minutes
    rows.extend(_row(i, speed=0.) for i in range(90, 94))
    rows.extend([_row(93, second=30, lat=49.5, lon=-126.), _row(93, second=50, speed=102.3)])
    before = list(ingest.candidates(pd.DataFrame(rows), DAY))
    assert before == [(VESSEL, "N48W128", 10, "0002" + "." * 76, "pacific")]
    future = [_row(i, speed=9.) for i in range(100, 175)]
    after = list(ingest.candidates(pd.DataFrame(future + rows), DAY))
    assert after == [(VESSEL, "N48W128", 10, "0002" + "." * 6 + "4" * 70, "pacific")]
    rows[-2]["latitude"] = 0.
    assert not list(ingest.candidates(pd.DataFrame(rows + future), DAY))

    final = [_row(i) for i in (1360, 1361, 1362, 1363, 1439, 1440)]
    final.extend(_row(i, VESSEL + 1) for i in range(1370, 1380))
    assert list(ingest.candidates(pd.DataFrame(final), DAY)) == [
        (VESSEL, "N28W092", 137, "2222" + "." * 75 + "2", "gulf")]


@pytest.mark.parametrize("shuffle", (False, True))
def test_parquet_boundaries_do_not_split_vessels_or_timestamp_conflicts(tmp_path, shuffle):
    # A conflicting timestamp spans two adjacent row groups. Both copies
    # disappear, leaving this vessel with only three observed minutes.
    rows = [_row(i) for i in (1300, 1301, 1302, 1302, 1303)]
    rows.extend(_row(i, VESSEL + 1) for i in range(1300, 1310))
    rows.extend(_row(i, VESSEL + 2) for i in range(1300, 1304))
    frame = pd.DataFrame(rows)
    if shuffle:
        frame = frame.sample(frac=1, random_state=123)
    path = tmp_path / "day.parquet"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, row_group_size=3)
    actual = ingest.read(path, DAY)
    assert actual == list(ingest.candidates(frame, DAY))
    assert [r[0] for r in actual] == [VESSEL + 1, VESSEL + 2]
    assert all(type(r[0]) is int for r in actual)


def _records(day):
    index = tuple(data.SHA).index(day)
    base = VESSEL + 1000 * (index + 1)
    # Include a historical ID in training, another only in evaluation, and
    # a current training ID on all later dates.
    ids = {VESSEL, VESSEL + 1000, *range(base, base + 100)}
    if day not in data.TRAIN:
        ids.add(VESSEL + 1)
    return [(v, "N28W092", 7 + v % 131, "3" * 80, "gulf") for v in sorted(ids)]


def test_policy_independent_sampling_and_caps(tmp_path):
    assert len(data.TRAIN) == 5 and len(data.VALID) == 2 and len(data.DAYS) == 11
    assert data.TRAIN + data.VALID + data.DAYS == tuple(sorted(data.SHA))
    assert set(data.DAYS).isdisjoint(data.archived())
    assert set(data.LIMIT[d] for d in data.TRAIN) == {1800}
    assert set(data.LIMIT[d] for d in data.VALID) == {900}
    assert set(data.LIMIT[d] for d in data.DAYS) == {1200}
    assert data.MIN_CASES == 100
    previous = data._read(data.prior.DATA / "dev.json")
    assert previous["exclusion_sha256"] == data.EXCLUSION_SHA256
    assert previous["previous_ids"] == data.PREVIOUS_IDS == 32852

    day = data.VALID[0]
    records = [(VESSEL + i, "N28W092", 7, "3" * 80, "gulf") for i in range(1300)]
    chosen, _ = data.panel(records, day, set(), set(), tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    changed = [(v, zone, tick, trace[:10] + "." * 70, region)
               for v, zone, tick, trace, region in reversed(records)]
    again, _ = data.panel(changed, day, set(), set(), other)
    assert len(chosen) == 900 and chosen == again
    with pytest.raises(ValueError, match="Duplicate"):
        data.panel(records + records[:1], day, set(), set(), tmp_path)
    with pytest.raises(ValueError, match="Too few"):
        data.panel(records[:99], data.DAYS[0], set(), set(), tmp_path)


@pytest.fixture
def staged(tmp_path, monkeypatch):
    scratch, output, previous = tmp_path / "raw", tmp_path / "public/cases", tmp_path / "prior"
    scratch.mkdir()
    previous.mkdir()
    old = scratch / data.EXCLUSIONS
    data._write(old, [VESSEL, VESSEL + 1])
    monkeypatch.setattr(data, "PREVIOUS_IDS", 2)
    monkeypatch.setattr(data, "EXCLUSION_SHA256", data.digest(old))
    data._write(previous / "dev.json", dict(exclusion_sha256=data.digest(old), previous_ids=2))
    monkeypatch.setattr(data.prior, "DATA", previous)
    monkeypatch.setattr(data, "archived", lambda: {"prior": "digest"})
    calls = []

    def synthetic(folder, day, mirror):
        assert folder == scratch
        calls.append(day)
        return _records(day)

    monkeypatch.setattr(data, "_candidates", synthetic)
    monkeypatch.setattr(data.prior, "recover", lambda *_: pytest.fail("Unexpected download"))
    benchmark = SimpleNamespace(TASKS=("slow",), SEEDS=(5,),
                                protocol=lambda root: {"dev_sha256": data.digest(root / "cases/dev.json")})
    monkeypatch.setattr(preference, "benchmark", benchmark, raising=False)
    return scratch, output, calls


def _lock(output):
    data._write(output.parent / "lock.json",
                dict(dev_sha256=data.digest(output / "dev.json"), fits=[dict(task="slow", seed=5)]))


def test_two_stages_exclude_prior_and_earlier_selections(staged):
    scratch, output, calls = staged
    data.prepare(scratch, output, "dev")
    assert tuple(calls) == data.DEV and not (output / "blind.json").exists()
    dev = data._read(output / "dev.json")
    private = data._read(scratch / data.DEVELOPMENT)
    assert len(private) == dev["distinct_panel_ids"] == 701
    assert VESSEL in private and VESSEL + 1 not in private
    assert dev["panels"][DAY]["historical_overlap"] == 1
    assert len(data.load(DAY, output)) == 101
    assert all(len(data.load(day, output)) == 100 for day in data.DEV[1:])
    with pytest.raises(FileNotFoundError):
        data.prepare(scratch, output, "blind")
    assert tuple(calls) == data.DEV
    _lock(output)
    data.prepare(scratch, output, "blind")
    assert tuple(calls) == tuple(data.SHA)
    blind = data._read(output / "blind.json")
    assert blind["distinct_panel_ids"] == 1100 and blind["excluded_ids"] == 702
    assert blind["lock_sha256"] == data.digest(output.parent / "lock.json")
    for day in data.DAYS:
        info = blind["panels"][day]
        assert info["historical_overlap"] == 0 and info["excluded_development"] == 3
        assert len(data.load(day, output)) == 100
        assert str(VESSEL) not in (output / f"{day}.csv").read_text()
    with pytest.raises(FileExistsError):
        data.prepare(scratch, output, "blind")


@pytest.mark.parametrize("changed", ["old", "new", "roster", "fits"])
def test_corrupt_inputs_fail_before_any_blind_access(staged, changed):
    scratch, output, calls = staged
    data.prepare(scratch, output, "dev")
    _lock(output)
    if changed == "old":
        (scratch / data.EXCLUSIONS).write_text("[]")
    elif changed == "new":
        (scratch / data.DEVELOPMENT).write_text("[]")
    elif changed == "roster":
        (output / f"{DAY}.csv").write_text("untrusted")
    else:
        path = output.parent / "lock.json"
        path.write_text('{"dev_sha256":"' + data.digest(output / "dev.json") + '"}')
    with pytest.raises(ValueError):
        data.prepare(scratch, output, "blind")
    assert tuple(calls) == data.DEV and not (output / "blind.json").exists()


def test_rejects_incomplete_release_and_private_files_in_public_directory(staged, monkeypatch):
    scratch, output, _ = staged
    with pytest.raises(ValueError, match="outside"):
        data.prepare(output / "scratch", output, "dev")
    monkeypatch.setattr(data, "_candidates", lambda _, day, mirror: [] if day == data.DEV[-1] else _records(day))
    with pytest.raises(ValueError, match="Too few"):
        data.prepare(scratch, output, "dev")
    assert not list(output.glob("*"))
    assert not (scratch / data.DEVELOPMENT).exists()
