"""One forward chronological holdout following the existing 22 development days."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from ..belief import data as source, split
from ..concurrent.data import _case_id, digest
from ..traffic import data as traffic
from ..hierarchical.prepare import digest as raw_digest
from ..recurrent.data import _read_ids, _rank
from ..scheduling.data import _read_panel
from ..scheduling.history import private
from ..world.data import _read, _write

ROOT = source.DATA.parent.parent / "utility"
DATA = ROOT / "cases"
PINS = _read(ROOT / "dates.json")
DAYS = tuple(sorted(PINS))
MODES = source.MODES


def check_dates():
    if (len(DAYS) != 8 or min(DAYS) <= max(split.DEV) or set(DAYS) & set(split.SHA)
            or len({p[0] for p in PINS.values()} | set(split.SHA.values())) != 38
            or len({d[:7] for d in DAYS}) != 2):
        raise ValueError("Invalid independent dates")


def stamp():
    check_dates()
    dev = source.manifest("dev")
    return dict(base=source.BASE, frozen=digest(ROOT/"lock.json"),
                development=digest(source.DATA/"dev.json"), excluded_ids=dev["distinct_ids"])


def manifest(folder=DATA):
    info = _read(folder/"blind.json")
    if any(info[k] != v for k,v in stamp().items()) or set(info["panels"]) != set(DAYS):
        raise ValueError("Modified study or dates")
    prior = info["excluded_ids"]
    for d in DAYS:
        row = info["panels"][d]
        first, second = [row[z] for z in MODES]
        coverage = row["coverage"]
        if (row["previous"] != prior or any(x["previous"] != prior for x in (first,second))
                or any(x["source_sha256"] != PINS[d][0] for x in (first,second))
                or row["new_ids"] != first["scored"]+second["scored"]-row["new_overlap"]
                or row["union"] != first["candidates"]+second["candidates"]-row["overlap"]
                or not 0 <= row["new_overlap"] <= min(first["scored"],second["scored"])
                or not 0 <= row["overlap"] <= min(first["candidates"],second["candidates"])
                or len(coverage["hourly_min"]) != 24 or min(coverage["hourly_min"]) < 1):
            raise ValueError("Invalid exclusion or coverage counts")
        prior += row["new_ids"]
    if prior != info["distinct_ids"]:
        raise ValueError("Identity count mismatch")
    return info


def load(day, mode, folder=DATA):
    if day in split.DEV:
        return source.load(day,mode)
    info = manifest(folder)["panels"][day][mode]
    return _read_panel(folder/mode/(day+".csv"),day,info)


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
             source_sha256=PINS[day][0], csv_sha256=digest(path))
    _read_panel(path, day, p)
    return ids, p


def prepare(scratch, checksum, folder=DATA):
    from .benchmark import check_lock
    original = stamp()
    if checksum != original["frozen"]:
        raise ValueError("Supply the frozen protocol checksum")
    check_lock()
    scratch, folder = scratch.resolve(), folder.resolve()
    if scratch.is_relative_to(folder) or folder.is_relative_to(scratch) or folder.exists():
        raise ValueError("Provide a new public directory separate from scratch")
    dev = source.manifest("dev")
    seen = _read_ids(private(scratch,source.ROSTER),dev["identities_sha256"],dev["distinct_ids"])
    for d in split.DEV:
        for z in MODES:
            source.load(d,z)
    panels = {}
    folder.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as temp:
        tmp = Path(temp)
        for z in MODES:
            (tmp/z).mkdir()
        for d in DAYS:
            path = private(scratch,f"ais-{d}.parquet")
            sha, size = PINS[d]
            if path.stat().st_size != size or raw_digest(path) != sha:
                raise ValueError("Unexpected NOAA object")
            rows, coverage = source._read_day(path,d)
            # _panel uses the same deterministic day-local numbering as development.
            a, b = (_panel(rows[z],d,seen,tmp/z) for z in MODES)
            one, two = a[0], b[0]
            union = one | two
            panels[d] = dict(previous=len(seen), union=len(union), new_ids=len(union-seen),
                             overlap=len(one & two), new_overlap=len((one & two)-seen),
                             coverage=coverage, day=a[1], rush=b[1])
            seen.update(union)
            print("Admitted",d,len(one),len(two),panels[d]["new_ids"],flush=True)
        if original != stamp():
            raise ValueError("Changed study during admission")
        _write(tmp/"blind.json",dict(**original,panels=panels,distinct_ids=len(seen)))
        manifest(tmp)
        for d in DAYS:
            for z in MODES:
                load(d,z,tmp)
        tmp.rename(folder)


if __name__ == "__main__":
    import pyarrow as pa
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args()
    prepare(args.scratch,args.lock_sha256,args.output)
