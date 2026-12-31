"""Forward NOAA replay. Verify the freeze and private development roster before decoding."""
import argparse
from base64 import b64encode
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import md5, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..concurrent.data import digest
from ..coverage import calibrate as c, data as source
from ..recurrent.data import _read_ids
from ..scheduling.data import _read_panel
from ..scheduling.history import private
from ..spatial import context
from ..world.data import _read, _write

ROOT = source.ROOT.parent / "event"
DATA = ROOT / "cases"
PLANNED = tuple("2026-"+d for d in
                "07-02 07-10 07-18 07-28 08-03 08-11 08-19 08-29 09-02 09-13 09-18 09-25".split())
PINS = _read(ROOT/"dates.json")


def check_dates():
    past = set(source.DEV + source.PLANNED + source.history.DEV)
    if (tuple(sorted(set(PLANNED))) != PLANNED or past.intersection(PLANNED)
            or set(PINS) != set(PLANNED) or PLANNED[0] <= max(source.DEV)
            or len({v[1] for v in PINS.values()}) != len(PINS)
            or {v[1] for v in PINS.values()} & {v[1] for v in source.PINS.values()}
            or Counter(d[:7] for d in PLANNED) != {"2026-07":4,"2026-08":4,"2026-09":4}):
        raise ValueError("Changed forward split or duplicate object")


def require_gap(cov):
    """Reject only for actual data gaps. Malformed accounting must halt the study."""
    missing = cov["missing"]
    hourly = cov["hourly_vessel_minutes"]
    minimum = cov["hourly_min"]
    if (len(hourly) != 24 or len(minimum) != 24 or min(minimum) < 0
            or missing != sorted(set(missing)) or not set(missing) <= set(range(1440))
            or {m//60 for m in missing} != {i for i,x in enumerate(minimum) if not x}
            or any(n < 60*k or (not n) != (sum(m//60 == i for m in missing) == 60)
                   for i,(n,k) in enumerate(zip(hourly,minimum)))
            or not sum(hourly) == cov["vessel_minutes"] <= cov["rows"]
            or (min(hourly) > 0 and len(missing) <= 30)):
        raise ValueError("Unexplained exclusion")


def verify_file(path, date):
    size, checksum, _ = PINS[date]
    h, cloud = sha256(), md5(usedforsecurity=False)
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20), b""):
            h.update(chunk)
            cloud.update(chunk)
    if path.stat().st_size != size or b64encode(cloud.digest()).decode() != checksum:
        raise ValueError("Unexpected NOAA object")
    return h.hexdigest()


def _decode(job):
    path, date = job
    checksum = verify_file(path,date)
    try:
        rows, matrix, coverage = source.read_day(path,date)
    except source.CoverageError as exc:
        require_gap(exc.coverage)
        return checksum,None,None,exc.coverage
    return checksum,rows,matrix,coverage


def stamp():
    check_dates()
    return dict(archive=source.BASE,pins=digest(ROOT/"dates.json"),frozen=digest(ROOT/"lock.json"),
                development=digest(source.DATA/"dev"/"manifest.json"))


def manifest(folder=DATA):
    obj = _read(folder/"manifest.json")
    panels, rejected = obj["panels"], obj["rejected"]
    if (obj["signature"] != stamp() or set(panels) & set(rejected)
            or set(panels) | set(rejected) != set(PLANNED) or not panels):
        raise ValueError("Changed manifest or incomplete calendar")
    n = source.manifest("dev")["distinct_ids"]
    for d in PLANNED:
        row = (rejected if d in rejected else panels)[d]
        if len(row["source_sha256"]) != 64:
            raise ValueError("Missing source digest")
        if d in rejected:
            require_gap(row["coverage"])
            continue
        source.check_coverage(row["coverage"])
        if (row["previous"] != n or row["repeats"] + row["scored"] != row["candidates"]
                or not 0 <= row["repeats"] <= min(n,row["candidates"]) or row["candidates"] < 1):
            raise ValueError("Invalid population")
        n += row["scored"]
    if n != obj["distinct_ids"]:
        raise ValueError("Wrong roster size")
    return obj


def days():
    panels = manifest()["panels"]
    return tuple(d for d in PLANNED if d in panels)


def prepare(scratch, lock, workers=1):
    from .benchmark import check_lock
    if DATA.exists():
        raise FileExistsError(DATA)
    expected = stamp()
    if lock != expected["frozen"]:
        raise ValueError("Wrong lock before holdout decode")
    check_lock()
    dev = source.manifest("dev")
    seen = _read_ids(private(scratch,source.ROSTER),dev["identities_sha256"],dev["distinct_ids"])
    jobs = [(private(scratch,f"ais-{d}.csv.zst"),d) for d in PLANNED]
    panels, rejected = {}, {}
    # Even with parallel decoding, admission order and first appearances are chronological.
    with TemporaryDirectory(dir=ROOT) as tmp, ProcessPoolExecutor(max_workers=workers) as pool:
        folder = Path(tmp)/"cases"
        folder.mkdir()
        for d,(checksum,rows,matrix,cov) in zip(PLANNED,pool.map(_decode,jobs),strict=True):
            if rows is None:
                rejected[d] = dict(source_sha256=checksum,coverage=cov)
                print("Excluded by coverage",d,len(cov["missing"]),flush=True)
            else:
                panels[d] = source.publish(d,checksum,rows,matrix,cov,seen,folder)
                print("Admitted",d,panels[d]["candidates"],panels[d]["scored"],flush=True)
        check_lock()
        _write(folder/"manifest.json",dict(signature=expected,panels=panels,rejected=rejected,
                                            distinct_ids=len(seen)))
        manifest(folder)
        folder.rename(DATA)


def load(date):
    if date in source.DEV:
        return source.load(date)
    meta = manifest()["panels"][date]
    return _read_panel(DATA/f"{date}.csv",date,meta)


def features(records, day, date):
    ordered = sorted(records,key=lambda r:r.case_id)
    path = DATA/"context"/f"{date}.csv"
    if (digest(path) != manifest()["panels"][date]["context_sha256"]
            or not np.array_equal(day.arrival,[r.arrival for r in ordered])):
        raise ValueError("Unaligned panel")
    with path.open(encoding="utf8",newline="") as f:
        reader = csv.reader(f)
        if next(reader) != context.HEADER:
            raise ValueError("Invalid context columns")
        matrix = []
        for row, record in zip(reader,ordered,strict=True):
            if row[0] != record.case_id or len(row) != len(context.HEADER):
                raise ValueError("Wrong context order or width")
            matrix.append([int(x) for x in row[1:]])
    a = np.asarray(matrix)
    if a.min() < 0 or a.max() > 255:
        raise ValueError("Invalid quantized features")
    return a/255.


def panel(date, models, rules):
    if date in source.DEV:
        return c.panel(date,models,rules)
    records = load(date)
    day = c.prior.prepare(records)
    zones = c.heads.temporal._zones(records,day)
    local = features(records,day,date)
    raw = c.spatial.model.predict(records,day,models[1],local=local)
    design = c.design(zones,day,local)
    base = c.heads.encoder.encode(day,models[0][0][0])
    adjusted = [c.adjust(design,zones,raw[:,:,j],rules[t+"-"+c.PROFILES[0]]["dual"]["mapping"])
                for j,t in enumerate(c.TASKS)]
    return c.heads.Panel(base,{"global":raw,"dual":np.stack(adjusted,axis=2)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch",type=Path,required=True)
    parser.add_argument("--lock-sha256",required=True)
    parser.add_argument("--workers",type=int,choices=range(1,5),default=1)
    args = parser.parse_args()
    prepare(args.scratch,args.lock_sha256,args.workers)
