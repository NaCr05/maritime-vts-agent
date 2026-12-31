"""Build staggered and rush-hour panels from the same pinned 24-hour US broadcasts."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.error import HTTPError

import numpy as np
import pandas as pd

from ..concurrent.data import _case_id, digest
from ..exchange import ingest as rush
from ..hierarchical.prepare import digest as raw_digest, obtain
from ..preference import ingest
from ..recurrent.data import _rank, _read_ids
from ..scheduling.data import _read_panel
from ..scheduling.history import private
from ..stream.prepare import _minutes
from ..traffic import data as traffic
from ..world.data import BASE, _read, _write
from .split import TRAIN, CAL, LEARN, VALID, DAYS, SHA

DEV = TRAIN + CAL + LEARN + VALID
MODES = ("day", "rush")
DATA = Path(__file__).resolve().parents[3] / "docs" / "belief" / "cases"
ROSTER = "belief-dev-ids.json"
MINUTES = 24 * 60


def _source(scratch, day, mirror, cache_only):
    name = f"ais-{day}.parquet"
    path = private(scratch, name)
    if cache_only:
        if not path.is_file():
            raise FileNotFoundError(path)
        if raw_digest(path) != SHA[day]:
            raise ValueError(f"Cached file checksum mismatch for {name}")
        return path
    base = BASE.replace("huggingface.co", "hf-mirror.com") if mirror else BASE
    try:
        return obtain(scratch, name, base + name, SHA[day])
    except HTTPError as exc:
        if not mirror or exc.code != 502:
            raise
        # Some mirror edge nodes cannot resolve the historical commit. A changed
        # object on main still cannot pass the original full-file checksum.
        current = base.split("/resolve/")[0] + "/resolve/main/clean/us/"
        return obtain(scratch, name, current + name + "?download=true", SHA[day])


def _coverage(counts, rows):
    """Measure actual support after resolving conflicts and duplicate reports."""
    if counts.shape != (MINUTES,) or counts.min() < 1 or counts.sum() > rows:
        raise ValueError("Incomplete UTC minute coverage")
    hourly = counts.reshape(24, 60)
    return dict(rows=rows, vessel_minutes=int(counts.sum()), minute_min=int(counts.min()),
                minute_median=float(np.median(counts)), hourly_min=hourly.min(axis=1).tolist(),
                hourly_vessel_minutes=hourly.sum(axis=1).tolist(),
                minute_sha256=sha256(counts.astype("<i8").tobytes()).hexdigest())


def _extract(frames, day):
    origin = pd.Timestamp(day, tz="UTC")
    counts = np.zeros(MINUTES, dtype=np.int64)
    rows = 0
    panels = {mode: [] for mode in MODES}
    for frame in frames:
        stamps = pd.to_datetime(frame.base_date_time, utc=True)
        if not ((stamps >= origin) & (stamps < origin + pd.Timedelta(days=1))).all():
            raise ValueError("Source includes timestamps outside the UTC day")
        rows += len(frame)
        for vessel in _minutes(frame, origin):
            counts[vessel[1]] += 1
            normal = ingest._window(day, *vessel)
            peak = rush._window(*vessel)
            if normal is not None:
                panels["day"].append(normal)
            if peak is not None:
                panels["rush"].append(peak)
    return panels, _coverage(counts, rows)


def _read_day(path, day):
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as parquet:
        return _extract(ingest._frames(parquet), day)


def _panel(rows, day, seen, folder):
    """Same case order and CSV as scheduling, using this split's source checksum."""
    by_id = {v: record for v, *record in rows}
    if not rows or len(by_id) != len(rows):
        raise ValueError("Missing or duplicate vessel")
    order = sorted(by_id, key=lambda v: _rank(day, v))
    public = [traffic.Record(_case_id(day, i), *by_id[v][:3], v not in seen)
              for i, v in enumerate(order, 1)]
    public.sort(key=lambda r: (r.arrival, r.case_id))
    path = folder / f"{day}.csv"
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(traffic.HEADER)
        for r in public:
            writer.writerow((r.case_id, r.zone, r.arrival, r.minutes, int(r.scored)))
    ids = set(by_id)
    p = dict(**traffic._counts(public), previous=len(seen), repeats=len(ids & seen),
             regions=dict(Counter(r[3] for r in by_id.values())),
             source_sha256=SHA[day], csv_sha256=digest(path))
    _read_panel(path, day, p)
    return ids, p


def _admit(day, panels, coverage, seen, folder):
    # Each scenario starts from yesterday's identical roster. Update only once.
    a, day_info = _panel(panels["day"], day, seen, folder / "day")
    b, rush_info = _panel(panels["rush"], day, seen, folder / "rush")
    union = a | b
    entry = dict(previous=len(seen), union=len(union), new_ids=len(union - seen),
                 overlap=len(a & b), new_overlap=len((a & b) - seen),
                 coverage=coverage, day=day_info, rush=rush_info)
    _check(day, entry, len(seen))
    seen.update(union)
    return entry


def _check(day, entry, n):
    c = entry["coverage"]
    mins, hourly = c["hourly_min"], c["hourly_vessel_minutes"]
    if (len(mins) != 24 or len(hourly) != 24 or min(mins) < 1
            or not min(mins) == c["minute_min"] <= c["minute_median"]
            or not sum(hourly) == c["vessel_minutes"] <= c["rows"]
            or any(total < m * 60 for total, m in zip(hourly, mins))
            or not re.fullmatch("[0-9a-f]{64}", c["minute_sha256"])):
        raise ValueError("Inconsistent full-day coverage")
    for mode in MODES:
        p = entry[mode]
        if (p["source_sha256"] != SHA[day] or p["previous"] != n or p["candidates"] <= 0
                or not re.fullmatch("[0-9a-f]{64}", p["csv_sha256"])
                or not 0 <= p["repeats"] <= min(n, p["candidates"])
                or p["scored"] != p["candidates"] - p["repeats"]
                or set(p["regions"]) - rush.REGIONS.keys()
                or sum(p["regions"].values()) != p["candidates"]
                or sum(p["arrivals"].values()) != p["candidates"]
                or any(not 7 <= int(t) <= (11 if mode == "rush" else 137) for t in p["arrivals"])):
            raise ValueError("Inconsistent source, counts or admission time")
    a, b = entry["day"], entry["rush"]
    common, fresh = entry["overlap"], entry["new_overlap"]
    if (entry["previous"] != n or not 0 <= fresh <= min(a["scored"], b["scored"])
            or not 0 <= common - fresh <= min(a["repeats"], b["repeats"])
            or a["candidates"] + b["candidates"] - common != entry["union"]
            or a["scored"] + b["scored"] - fresh != entry["new_ids"]
            or entry["union"] - entry["new_ids"] > n):
        raise ValueError("Inconsistent joint roster")


def _stamp(stage, directory):
    if tuple(SHA) != DEV + DAYS or tuple(sorted(set(SHA))) != DEV + DAYS:
        raise ValueError("Expected distinct chronological UTC dates")
    if stage == "dev":
        return dict(base=BASE, excluded_ids=0)
    if stage == "blind":
        return dict(base=BASE, lock_sha256=digest(directory.parent / "lock.json"),
                    dev_sha256=digest(directory / "dev.json"),
                    excluded_ids=manifest("dev", directory)["distinct_ids"])
    raise ValueError("Invalid stage")


def manifest(stage="blind", directory=DATA):
    directory = Path(directory)
    stamp = _stamp(stage, directory)
    days = DEV if stage == "dev" else DAYS
    audit = _read(directory / f"{stage}.json")
    if (any(audit[k] != v for k, v in stamp.items()) or set(audit["panels"]) != set(days)
            or not re.fullmatch("[0-9a-f]{64}", audit["identities_sha256"])):
        raise ValueError("Changed lock, source or split")
    n = stamp["excluded_ids"]
    for day in days:
        entry = audit["panels"][day]
        _check(day, entry, n)
        n += entry["new_ids"]
    if n != audit["distinct_ids"]:
        raise ValueError("Changed cumulative identities")
    return audit


def load(day, mode, directory=DATA):
    if day not in SHA or mode not in MODES:
        raise ValueError("Unknown date or admission mode")
    info = manifest("dev" if day in DEV else "blind", directory)["panels"][day][mode]
    return _read_panel(Path(directory) / mode / f"{day}.csv", day, info)


def _blind_roster(scratch, output, stamp, lock_sha256):
    if lock_sha256 != stamp["lock_sha256"]:
        raise ValueError("Expected the frozen lock digest before blind decoding")
    from .benchmark import read_lock

    read_lock(output.parent)
    dev = manifest("dev", output)
    for day, entry in dev["panels"].items():
        for mode in MODES:
            _read_panel(output / mode / f"{day}.csv", day, entry[mode])
    return _read_ids(private(scratch, ROSTER), dev["identities_sha256"], dev["distinct_ids"])


def prepare(scratch, output=DATA, stage="dev", mirror=False, cache_only=False, lock_sha256=None):
    scratch, output = Path(scratch).resolve(), Path(output).resolve()
    roster = private(scratch, ROSTER)
    if scratch.is_relative_to(output) or output.is_relative_to(scratch):
        raise ValueError("Keep private files separate from public data")
    if mirror and cache_only:
        raise ValueError("Cannot use a mirror in cache-only mode")
    stamp = _stamp(stage, output)
    days = DEV if stage == "dev" else DAYS
    audit = output / f"{stage}.json"
    if (audit.exists() or any((output / mode).is_symlink() for mode in MODES)
            or any((output / m / f"{d}.csv").exists() for m in MODES for d in days)):
        raise FileExistsError(output)
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    seen = set() if stage == "dev" else _blind_roster(scratch, output, stamp, lock_sha256)
    panels = {}
    with TemporaryDirectory(dir=scratch) as tmp:
        folder = Path(tmp)
        for mode in MODES:
            (folder / mode).mkdir()
        for day in days:
            source = _source(scratch, day, mirror, cache_only)
            records, coverage = _read_day(source, day)
            info = _admit(day, records, coverage, seen, folder)
            panels[day] = info
            print("Admitted", stage, day, info["day"]["candidates"], info["rush"]["candidates"],
                  info["new_ids"], len(seen), flush=True)
        path = folder / "ids.json"
        _write(path, sorted(seen))
        path.chmod(0o600)
        checksum = digest(path)
        if stamp != _stamp(stage, output):
            raise ValueError("Source or lock changed during extraction")
        if stage == "dev":
            path.replace(roster)
        for mode in MODES:
            (output / mode).mkdir(parents=True, exist_ok=True)
            for day in days:
                name = f"{day}.csv"
                with (output / mode / name).open("xb") as out:
                    out.write((folder / mode / name).read_bytes())
        _write(audit, dict(**stamp, panels=panels, distinct_ids=len(seen), identities_sha256=checksum))
    return manifest(stage, output)


if __name__ == "__main__":
    import pyarrow as pa

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--stage", required=True, choices=("dev", "blind"))
    parser.add_argument("--lock-sha256")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mirror", action="store_true")
    mode.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    prepare(args.scratch, args.output, args.stage, args.mirror, args.cache_only, args.lock_sha256)
