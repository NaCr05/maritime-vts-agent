"""Two scales of ambient AIS reception at admission, excluding the focal vessel."""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from ..belief import data as source, split
from ..concurrent.data import _case_id, digest
from ..preference import ingest
from ..recurrent.data import _rank
from ..stream.prepare import _minutes

ROOT = source.DATA.parent.parent / "spatial"
COLUMNS = ("active", "density", "previous", "lost")
HEADER = ["case_id"] + [k+"_"+s for s in ("quarter","degree") for k in COLUMNS]


def sources():
    return {d:digest(ROOT/"context"/f"{d}.csv") for d in split.TRAIN}


def features(records, day):
    ordered = sorted(records,key=lambda r:r.case_id)
    key = ordered[0].case_id[1:9]
    d = f"{key[:4]}-{key[4:6]}-{key[6:]}"
    path = ROOT/("context" if d in split.DEV else "cases/context")/f"{d}.csv"
    if not np.array_equal(day.arrival, [r.arrival for r in ordered]):
        raise ValueError("Unaligned panel")
    with path.open(encoding="utf8",newline="") as f:
        reader = csv.reader(f)
        if next(reader) != HEADER:
            raise ValueError("Invalid context columns")
        matrix = []
        for row,record in zip(reader,ordered,strict=True):
            if row[0] != record.case_id or len(row) != len(HEADER):
                raise ValueError("Wrong context order or width")
            matrix.append([int(x) for x in row[1:]])
    a = np.asarray(matrix)
    if a.min() < 0 or a.max() > 255:
        raise ValueError("Invalid quantized features")
    return a/255.


def scale(ship, tick, lat, lon, counts, index, factor):
    """Input is ordered by ship then UTC bin with one row per active bin."""
    cell = np.floor((lat+90)*factor).astype(np.int64)*2048 + np.floor((lon+180)*factor).astype(np.int64)
    key = cell*256 + tick
    persistent = np.r_[False, (ship[1:] == ship[:-1]) & (key[1:] == key[:-1]+1)]
    keys, code, active = np.unique(key,return_inverse=True,return_counts=True)
    here = code[index]
    prev = np.searchsorted(keys,key[index]-1)
    n = active[here]-1
    old = np.where(keys[prev] == key[index]-1,active[prev],0)-persistent[index]
    still = np.bincount(code,weights=persistent)[here]-persistent[index]
    minutes = np.bincount(code,weights=counts)[here]-counts[index]
    density = minutes/(10*np.maximum(n,1))
    return np.stack((np.log1p(n)/6, density, np.log1p(old)/6, (old-still)/(old+2)),axis=1)


def aggregate(vessels, date):
    """Aggregate all valid peers, including those never eligible for scheduling."""
    arrays = [[],[],[],[],[]]
    anchors, total = {},0
    for i,(vessel,t,s,y,x) in enumerate(vessels):
        tick = t//10
        ends = np.flatnonzero(np.r_[tick[1:] != tick[:-1],True])
        bins = tick[ends]
        for col,vals in zip(arrays,(np.full(len(bins),i),bins,y[ends],x[ends],np.diff(ends,prepend=-1)),strict=True):
            col.append(vals)
        admission = ingest._window(date,vessel,t,s,y,x)
        if admission is not None:
            if vessel in anchors:
                raise ValueError("Repeated vessel")
            anchors[vessel] = total + int(bins.searchsorted(admission[2]-1))
        total += len(bins)
    order = sorted(anchors,key=lambda v:_rank(date,v))
    idx = np.array([anchors[v] for v in order])
    if not len(idx):
        raise ValueError("Empty panel")
    values = [np.concatenate(a) for a in arrays]
    local = np.column_stack([scale(*values,idx,k) for k in (4,1)])
    return order, np.rint(255*np.clip(local,0,1)).astype(np.uint8)


def extract(path, date, records, output):
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as f:
        origin = pd.Timestamp(date,tz="UTC")
        vessels = (r for frame in ingest._frames(f) for r in _minutes(frame,origin))
        order, a = aggregate(vessels,date)
    output.mkdir(exist_ok=True,parents=True)
    with (output/f"{date}.csv").open("x",encoding="utf8",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(HEADER)
        for rank,(r,row) in enumerate(zip(sorted(records,key=lambda r:r.case_id),a,strict=True),1):
            if r.case_id != _case_id(date,rank):
                raise ValueError("Mismatched anonymous roster")
            writer.writerow([r.case_id,*row])
    return set(order)


def development(scratch, output, date):
    if date not in split.DEV:
        raise ValueError("Development only")
    path = source._source(scratch,date,False,True)
    ids = extract(path,date,source.load(date,"day"),output)
    print("Context",date,len(ids),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--date",choices=split.DEV)
    args = parser.parse_args()
    for day in ([args.date] if args.date else split.DEV):
        development(args.scratch,args.output,day)
