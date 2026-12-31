"""Complete US daily NOAA objects, with the inherited model roster kept private."""
import argparse
from base64 import b64encode
from collections import Counter
import csv
from hashlib import md5, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..belief import data as history
from ..concurrent.data import _case_id, digest
from ..exchange.source import BASE
from ..preference.ingest import _window
from ..recurrent.data import _read_ids
from ..scheduling.data import _read_panel
from ..scheduling.history import private
from ..spatial import context
from ..stream.prepare import _minutes
from ..traffic import data as traffic
from ..world.data import _read, _write

ROOT = context.ROOT.parent / "coverage"
DATA = ROOT / "cases"
TRAIN = tuple("2025-"+d for d in "01-14 03-12 05-10 07-18 08-04 09-17 10-11 12-14".split())
CAL = ("2026-03-18","2026-03-29","2026-04-10","2026-04-24")
LEARN = ("2026-05-04","2026-05-19","2026-06-03","2026-06-12")
VALID = ("2026-06-21","2026-06-28")
DEV = TRAIN + CAL + LEARN + VALID
PLANNED = tuple("2026-"+d for d in "07-03 07-12 07-20 07-29 08-05 08-14 08-22 08-31 09-03 09-12 09-20 09-29".split())
# The original 30-minute rule stopped decoding before scoring.
# Publish the raw coverage failure separately and never substitute another date.
REJECTED = _read(ROOT/"rejected.json")
DAYS = tuple(d for d in PLANNED if d not in REJECTED)
ROSTER = "coverage-development.json"
PINS = _read(ROOT/"dates.json")
MINUTES = 1440


def check_dates():
    if (tuple(sorted(set(DEV + PLANNED))) != DEV + PLANNED or set(PINS) != set(DEV + PLANNED)
            or len({v[1] for v in PINS.values()}) != len(PINS)
            or min(CAL) <= max(history.DEV) or set(history.DEV) & set(DEV + PLANNED)
            or Counter(d[:7] for d in PLANNED) != {"2026-07":4, "2026-08":4, "2026-09":4}):
        raise ValueError("Wrong forward split or duplicate source")
    if (set(REJECTED) != {"2026-07-03"} or
            digest(ROOT/"rejected.json") != "e6d5020ade968a80713eea3cdb9598d9a747281b2d2d1c73358d9e79202ffdc4"):
        raise ValueError("Changed exclusion audit")
    for obj in REJECTED.values():
        try:
            check_coverage(obj["coverage"])
        except CoverageError:
            continue
        raise ValueError("Cannot exclude an eligible day")


def verify_file(path, day):
    """Check against Azure HEAD before parsing. Keep SHA-256 for reproducibility."""
    size, checksum, _ = PINS[day]
    h, cloud = sha256(), md5(usedforsecurity=False)
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20), b""):
            h.update(chunk)
            cloud.update(chunk)
    if path.stat().st_size != size or b64encode(cloud.digest()).decode() != checksum:
        raise ValueError("Unexpected NOAA object")
    return h.hexdigest()


def read_day(path, date):
    """Read all five required columns. Preserve ties for conflict resolution."""
    import pyarrow as pa
    from pyarrow import csv as arrow

    fields = dict(mmsi=pa.float64(), base_date_time=pa.timestamp("s"),
                  longitude=pa.float64(), latitude=pa.float64(), sog=pa.float64())
    options = arrow.ConvertOptions(column_types=fields, include_columns=list(fields))
    with pa.input_stream(str(path), compression="zstd") as stream:
        table = arrow.read_csv(stream, read_options=arrow.ReadOptions(use_threads=False),
                               convert_options=options)
    frame = table.to_pandas(use_threads=False, self_destruct=True)
    del table
    return extract(frame, date)


def extract(frame, date):
    start = pd.Timestamp(date, tz="UTC")
    stamps = pd.to_datetime(frame.base_date_time, utc=True)
    if not ((stamps >= start) & (stamps < start + pd.Timedelta(days=1))).all():
        raise ValueError("Unexpected UTC date")
    counts = np.zeros(MINUTES, dtype=np.int64)
    by_ship = {}

    def collect():
        for row in _minutes(frame, start):
            counts[row[1]] += 1
            record = _window(date, *row)
            if record is not None:
                by_ship[record[0]] = record[1:]
            yield row

    order, matrix = context.aggregate(collect(), date)
    if len(by_ship) != len(order) or set(by_ship) != set(order):
        raise ValueError("Inconsistent context roster")
    hourly = counts.reshape(24, 60)
    coverage = dict(rows=len(frame), vessel_minutes=int(counts.sum()),
                    hourly_min=hourly.min(1).tolist(), hourly_vessel_minutes=hourly.sum(1).tolist(),
                    missing=np.flatnonzero(counts == 0).tolist(),
                    minute_sha256=sha256(counts.astype("<i8").tobytes()).hexdigest())
    check_coverage(coverage)
    return [(v,*by_ship[v]) for v in order], matrix, coverage


class CoverageError(ValueError):
    def __init__(self, cov):
        super().__init__("Invalid day coverage")
        self.coverage = cov


def check_coverage(cov):
    # Retain short gaps explicitly. Never fabricate messages or replace dates.
    hours, counts, missing = cov["hourly_min"], cov["hourly_vessel_minutes"], cov["missing"]
    if (len(hours) != 24 or len(counts) != 24 or min(hours) < 0 or min(counts) <= 0
            or len(missing) > 30 or missing != sorted(set(missing))
            or {i//60 for i in missing} != {i for i,m in enumerate(hours) if m == 0}
            or any(n < 60*m for n,m in zip(counts, hours))
            or not sum(counts) == cov["vessel_minutes"] <= cov["rows"]):
        raise CoverageError(cov)


def publish(date, source_sha256, rows, matrix, coverage, seen, folder):
    ids = {v for v,*_ in rows}
    if not rows or len(ids) != len(rows) or matrix.shape != (len(rows), 8):
        raise ValueError("Duplicate or missing admissions")
    records = [traffic.Record(_case_id(date,i), zone, tick, trace, v not in seen)
               for i,(v,zone,tick,trace,_) in enumerate(rows,1)]
    local = folder/"context"/f"{date}.csv"
    local.parent.mkdir(exist_ok=True)
    with local.open("x",newline="",encoding="utf8") as f:
        out = csv.writer(f,lineterminator="\n")
        out.writerow(context.HEADER)
        # Case ranks may exceed four digits. Inference sorts IDs lexicographically.
        for r,x in sorted(zip(records, matrix, strict=True), key=lambda item:item[0].case_id):
            out.writerow([r.case_id,*x])
    records.sort(key=lambda r:(r.arrival,r.case_id))
    path = folder/f"{date}.csv"
    with path.open("x",newline="",encoding="utf8") as f:
        out = csv.writer(f,lineterminator="\n")
        out.writerow(traffic.HEADER)
        for r in records:
            out.writerow([r.case_id,r.zone,r.arrival,r.minutes,int(r.scored)])
    meta = dict(**traffic._counts(records), previous=len(seen), repeats=len(ids & seen),
                regions=dict(Counter(r[-1] for r in rows)), coverage=coverage,
                source_sha256=source_sha256, csv_sha256=digest(path), context_sha256=digest(local))
    _read_panel(path,date,meta)
    seen.update(ids)
    return meta


def stamp(stage):
    check_dates()
    if stage == "dev":
        return dict(archive=BASE, pins=digest(ROOT/"dates.json"),
                    inherited=digest(history.DATA/"dev.json"), source=digest(__file__))
    if stage == "blind":
        return dict(archive=BASE, pins=digest(ROOT/"dates.json"),
                    frozen=digest(ROOT/"lock.json"), development=digest(DATA/"dev"/"manifest.json"))
    raise ValueError("Unknown stage")


def manifest(stage, folder=None):
    folder = DATA/stage if folder is None else folder
    obj = _read(folder/"manifest.json")
    dates = DEV if stage == "dev" else DAYS
    if obj["signature"] != stamp(stage) or set(obj["panels"]) != set(dates):
        raise ValueError("Changed manifest")
    n = 0 if stage == "dev" else manifest("dev")["distinct_ids"]
    for d in dates:
        row = obj["panels"][d]
        if d == CAL[0]:
            k = obj["inherited_added"]
            if not 0 <= k <= history.manifest("dev")["distinct_ids"]:
                raise ValueError("Invalid inherited roster")
            n += k
        check_coverage(row["coverage"])
        if (row["previous"] != n or row["repeats"] + row["scored"] != row["candidates"]
                or not 0 <= row["repeats"] <= min(n,row["candidates"])
                or len(row["source_sha256"]) != 64 or row["candidates"] < 1):
            raise ValueError("Invalid population")
        n += row["scored"]
    if n != obj["distinct_ids"]:
        raise ValueError("Wrong roster size")
    return obj


def prepare(scratch, stage, lock=None):
    scratch = Path(scratch).resolve()
    folder = DATA/stage
    expected = stamp(stage)
    if folder.exists():
        raise FileExistsError(folder)
    roster = private(scratch, ROSTER)
    if stage == "blind":
        if lock != expected["frozen"]:
            raise ValueError("Wrong lock before holdout decode")
        from .benchmark import check_lock
        check_lock()
        for day,excluded in REJECTED.items():
            path = private(scratch,f"ais-{day}.csv.zst")
            if verify_file(path,day) != excluded["source_sha256"]:
                raise ValueError("Rejected object changed")
            try:
                read_day(path,day)
            except CoverageError as exc:
                if exc.coverage != excluded["coverage"]:
                    raise ValueError("Different rejection evidence") from exc
            else:
                raise ValueError("An excluded date now passes the guard")
        dev = manifest("dev")
        seen = _read_ids(roster,dev["identities_sha256"],dev["distinct_ids"])
    else:
        seen = set()
    DATA.mkdir(parents=True,exist_ok=True)
    panels = {}
    info = dict(signature=expected,panels=panels)
    with TemporaryDirectory(dir=DATA) as tmp:
        work = Path(tmp)/stage
        work.mkdir()
        for d in (DEV if stage == "dev" else DAYS):
            if d == CAL[0]:
                prev = history.manifest("dev")
                old = _read_ids(private(scratch,history.ROSTER),prev["identities_sha256"],
                                prev["distinct_ids"])
                info["inherited_added"] = len(old-seen)
                seen.update(old)
            path = private(scratch,f"ais-{d}.csv.zst")
            checksum = verify_file(path,d)
            panels[d] = publish(d,checksum,*read_day(path,d),seen,work)
            print("Admitted",d,panels[d]["candidates"],panels[d]["scored"], flush=True)
        info["distinct_ids"] = len(seen)
        if stage == "dev":
            with TemporaryDirectory(dir=scratch) as tmp2:
                fresh = Path(tmp2)/ROSTER
                _write(fresh,sorted(seen))
                fresh.chmod(0o600)
                info["identities_sha256"] = digest(fresh)
                if roster.exists():
                    _read_ids(roster,info["identities_sha256"],len(seen))
                else:
                    fresh.rename(roster)
        _write(work/"manifest.json",info)
        manifest(stage,work)
        work.rename(folder)


def _entry(d):
    if d not in DEV + DAYS:
        raise ValueError("Date outside study")
    stage = "dev" if d in DEV else "blind"
    return DATA/stage, manifest(stage)["panels"][d]


def signature(dates):
    result = {}
    for d in dates:
        folder, meta = _entry(d)
        record = dict(csv_sha256=digest(folder/f"{d}.csv"),
                      context_sha256=digest(folder/"context"/f"{d}.csv"))
        if any(meta[k] != v for k,v in record.items()):
            raise ValueError("Changed input")
        result[d] = record
    return result


def load(date):
    folder, meta = _entry(date)
    return _read_panel(folder/f"{date}.csv",date,meta)


def features(records, day):
    ordered = sorted(records,key=lambda r:r.case_id)
    key = ordered[0].case_id[1:9]
    d = f"{key[:4]}-{key[4:6]}-{key[6:]}"
    folder, meta = _entry(d)
    path = folder/"context"/f"{d}.csv"
    if (digest(path) != meta["context_sha256"]
            or not np.array_equal(day.arrival, [r.arrival for r in ordered])):
        raise ValueError("Unaligned panel")
    with path.open(encoding="utf8",newline="") as f:
        reader = csv.reader(f)
        if next(reader) != context.HEADER:
            raise ValueError("Invalid context columns")
        matrix = []
        for row,record in zip(reader,ordered,strict=True):
            if row[0] != record.case_id or len(row) != len(context.HEADER):
                raise ValueError("Wrong context order or width")
            matrix.append([int(x) for x in row[1:]])
    a = np.asarray(matrix)
    if a.min() < 0 or a.max() > 255:
        raise ValueError("Invalid quantized features")
    return a/255.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch",type=Path,required=True)
    parser.add_argument("--stage",choices=("dev","blind"),required=True)
    parser.add_argument("--lock-sha256")
    args = parser.parse_args()
    prepare(args.scratch,args.stage,args.lock_sha256)
