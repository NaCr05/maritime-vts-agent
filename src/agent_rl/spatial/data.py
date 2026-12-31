"""Admit all remaining new dates after development. Do not decode until freeze."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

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
        if (row["previous"] != n or row["source_sha256"] != PINS[d][0]
                or len(cov["hourly_min"]) != 24 or min(cov["hourly_min"]) < 1
                or min(cov["hourly_min"]) != cov["minute_min"]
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
    pools, coverage = source._read_day(path,date)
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
