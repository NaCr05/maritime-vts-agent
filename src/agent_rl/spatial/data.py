"""Admit all remaining new dates after development. Do not decode until freeze."""
import argparse
import csv
from hashlib import sha256
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..belief import data as source, split
from ..concurrent.data import _case_id, digest
from ..hierarchical.prepare import digest as raw_digest
from ..recurrent.data import _read_ids, _rank
from ..scheduling.data import _read_panel
from ..scheduling.history import private
from ..traffic import data as traffic
from ..utility import data as previous
from ..world.data import _read, _write
from . import context

ROOT = context.ROOT
DATA = ROOT/"cases"
PINS = _read(ROOT/"dates.json")
DAYS = tuple(sorted(PINS))
# After the original coverage guard stopped ingestion, audit the exact gap.
# Never synthesize AIS reports or pretend this date is a complete UTC day.
GAP_DAY = "2026-04-27"
GAP = list(range(482,487))
COMPLETE = tuple(d for d in DAYS if d != GAP_DAY)


def check_coverage(date, cov):
    hourly = cov["hourly_min"]
    expected = GAP if date == GAP_DAY else []
    if (len(hourly) != 24 or cov.get("missing_utc_minutes",[]) != expected
            or [h for h,v in enumerate(hourly) if v == 0] != sorted({i//60 for i in expected})
            or cov["minute_min"] != min(hourly) or min(hourly) < 0
            or cov["vessel_minutes"] != sum(cov["hourly_vessel_minutes"])):
        raise ValueError("Unexpected UTC coverage")


def read_day(path,date):
    if date != GAP_DAY:
        return source._read_day(path,date)
    import pyarrow.parquet as pq
    counts = np.zeros(1440,dtype=np.int64)
    origin = pd.Timestamp(date,tz="UTC")
    admitted,rows = [],0
    with pq.ParquetFile(path) as f:
        for frame in source.ingest._frames(f):
            stamps = pd.to_datetime(frame.base_date_time,utc=True)
            if not ((stamps >= origin) & (stamps < origin+pd.Timedelta(days=1))).all():
                raise ValueError("Timestamps outside declared UTC date")
            rows += len(frame)
            for vessel in source._minutes(frame,origin):
                counts[vessel[1]] += 1
                chosen = source.ingest._window(date,*vessel)
                if chosen is not None:
                    admitted.append(chosen)
    hourly = counts.reshape(24,60)
    coverage = dict(rows=rows,vessel_minutes=int(counts.sum()),minute_min=int(counts.min()),
                    minute_median=float(np.median(counts)),hourly_min=hourly.min(1).tolist(),
                    hourly_vessel_minutes=hourly.sum(1).tolist(),
                    minute_sha256=sha256(counts.astype("<i8").tobytes()).hexdigest(),
                    missing_utc_minutes=np.flatnonzero(counts == 0).tolist())
    check_coverage(date,coverage)
    return {"day":admitted},coverage


def check_dates():
    old = set(split.SHA) | set(previous.DAYS)
    known = set(split.SHA.values()) | {v[0] for v in previous.PINS.values()}
    hashes = {v[0] for v in PINS.values()}
    if (len(DAYS) != 9 or min(DAYS) <= max(split.DEV) or old.intersection(DAYS)
            or len(hashes) != len(DAYS) or hashes & known
            or Counter(d[:7] for d in DAYS) != {"2026-03":1, "2026-04":8}):
        raise ValueError("Invalid prospective dates")


def stamp():
    check_dates()
    dev = source.manifest("dev")
    return dict(source=source.BASE, frozen=digest(ROOT/"lock.json"),
                development=digest(source.DATA/"dev.json"), excluded_ids=dev["distinct_ids"])


def manifest(folder=DATA):
    info = _read(folder/"blind.json")
    if any(info[k] != v for k,v in stamp().items()) or set(info["panels"]) != set(DAYS):
        raise ValueError("Modified dates or protocol")
    n = info["excluded_ids"]
    for d in DAYS:
        row = info["panels"][d]
        cov = row["coverage"]
        check_coverage(d,cov)
        if (row["previous"] != n or row["source_sha256"] != PINS[d][0]
                or row["scored"]+row["repeats"] != row["candidates"]
                or digest(folder/"context"/f"{d}.csv") != row["context_sha256"]):
            raise ValueError("Invalid coverage, context, source or identity counts")
        n += row["scored"]
    if n != info["distinct_ids"]:
        raise ValueError("Invalid final roster")
    return info


def load(date):
    if date in split.DEV:
        return source.load(date,"day")
    if date not in DAYS:
        raise ValueError("Unknown date")
    return _read_panel(DATA/f"{date}.csv", date, manifest()["panels"][date])


def admit(date, path, seen, folder):
    sha, size = PINS[date]
    if path.stat().st_size != size or raw_digest(path) != sha:
        raise ValueError("Unexpected day file")
    pools, coverage = read_day(path,date)
    rows = pools["day"]
    order = sorted(rows,key=lambda r:_rank(date,r[0]))
    ids = {v for v,*_ in rows}
    if not rows or len(rows) != len(ids):
        raise ValueError("Empty or duplicate admission")
    records = [traffic.Record(_case_id(date,i),zone,t,trace,v not in seen)
               for i,(v,zone,t,trace,_) in enumerate(order,1)]
    records.sort(key=lambda r:(r.arrival,r.case_id))
    file = folder/f"{date}.csv"
    with file.open("x",newline="",encoding="utf8") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(traffic.HEADER)
        for r in records:
            writer.writerow((r.case_id,r.zone,r.arrival,r.minutes,int(r.scored)))
    if context.extract(path,date,records,folder/"context") != ids:
        raise ValueError("Inconsistent context roster")
    meta = dict(**traffic._counts(records), previous=len(seen), repeats=len(ids & seen),
                regions=dict(Counter(r[-1] for r in rows)), coverage=coverage,
                source_sha256=sha, csv_sha256=digest(file),
                context_sha256=digest(folder/"context"/file.name))
    _read_panel(file,date,meta)
    seen.update(ids)
    return meta


def prepare(scratch, folder, checksum):
    from .benchmark import check_lock
    info = stamp()
    if checksum != info["frozen"]:
        raise ValueError("Wrong pre-decode lock")
    check_lock()
    folder, scratch = folder.resolve(), scratch.resolve()
    if folder.exists() or folder.is_relative_to(scratch) or scratch.is_relative_to(folder):
        raise ValueError("Choose a new folder outside raw storage")
    dev = source.manifest("dev")
    seen = _read_ids(private(scratch,source.ROSTER),dev["identities_sha256"],dev["distinct_ids"])
    folder.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        work = Path(tmp)/"cases"
        work.mkdir()
        panels = {}
        for date in DAYS:
            panels[date] = admit(date,private(scratch,f"ais-{date}.parquet"),seen,work)
            row = panels[date]
            print("Admitted",date,row["candidates"],row["scored"],flush=True)
        _write(work/"blind.json",dict(info,panels=panels,distinct_ids=len(seen)))
        manifest(work)
        work.rename(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--lock-sha256",required=True)
    args = parser.parse_args()
    prepare(args.scratch,args.output,args.lock_sha256)
