"""Rebuild the distributed evidence from pinned public AIS broadcast files.

The official 2024 source uses the first Parquet row group and three columns.
Read only the two byte ranges containing those columns and the footer.
Raw files stay in the explicitly provided scratch directory.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from .data import DATA, HEADER, SPLITS
from .events import encode


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def obtain(folder, name, url, expected, interval=None):
    """Verify both downloads and pre-existing local source files."""
    path = folder / name
    if not path.exists():
        temp = path.with_suffix(path.suffix + ".partial")
        headers = {} if interval is None else {"Range": "bytes=%d-%d" % tuple(interval)}
        with urlopen(Request(url, headers=headers), timeout=180) as response, temp.open("wb") as f:
            if interval and response.status != 206:
                raise ValueError("Parquet host did not honor the range request")
            for chunk in iter(lambda: response.read(1 << 20), b""):
                f.write(chunk)
        if digest(temp) != expected:
            raise ValueError(f"Download checksum mismatch for {name}")
        temp.replace(path)
    elif digest(path) != expected:
        raise ValueError(f"Cached file checksum mismatch for {name}")
    return path


def direct(folder, source):
    import pyarrow.parquet as pq

    pieces = [(item["bytes"][0], obtain(folder, item["name"], source["url"], item["sha256"], item["bytes"]))
              for item in source["ranges"]]
    path = folder / "first-group.sparse"
    with path.open("wb") as stream:
        for offset, piece in pieces:
            stream.seek(offset)
            stream.write(piece.read_bytes())
    with pq.ParquetFile(path) as parquet:
        table = parquet.read_row_group(0, columns=["mmsi", "base_date_time", "sog"])
    return table.to_pandas()


def cleaned(folder, source, dates):
    import pyarrow.parquet as pq

    files = []
    for day in dates:
        name = f"ais-{day}.parquet"
        files.append(obtain(folder, name, source["base"] + name, source["files"][name]))
    return pq.read_table(files, columns=["mmsi", "base_date_time", "sog", "latitude", "longitude"]).to_pandas()


def select(frame, start, hours, batches, used):
    """Assign on observed time span and movement before computing any task labels."""
    stamps = pd.to_datetime(frame["base_date_time"], utc=True).dt.tz_localize(None)
    begin = pd.Timestamp(start)
    keep = (frame.mmsi.between(200000000, 799999999) & frame.sog.between(0, 102.2)
            & stamps.ge(begin) & stamps.lt(begin + pd.Timedelta(hours=hours)))
    if hours > 3:
        keep &= frame.latitude.between(-90, 90) & frame.longitude.between(-180, 180)
    valid = frame.loc[keep].copy()
    valid["base_date_time"] = stamps.loc[keep]
    valid = valid.drop_duplicates(["mmsi", "base_date_time"], keep=False)
    stats = valid.groupby("mmsi").agg(n=("sog", "size"), fastest=("sog", "max"),
                                     first=("base_date_time", "min"), last=("base_date_time", "max"))
    if hours > 3:
        lat, lon = (valid.groupby("mmsi")[k].median() for k in ("latitude", "longitude"))
        east = lat.between(25, 46) & lon.between(-83, -65)
        gulf = lat.between(25, 31) & lon.between(-98, -83)
        pacific = lat.between(32, 49) & lon.between(-125, -116)
        regions = {"east_gulf": east | gulf, "pacific": pacific}
        minimum, span = 240, 36
    else:
        regions = {"all": pd.Series(True, index=stats.index)}
        minimum, span = 60, 1
    eligible = ((stats.n >= minimum) & (stats.fastest >= 3)
                & ((stats["last"] - stats["first"]) >= pd.Timedelta(hours=span)))
    available, selected = {}, {}
    for split, region in batches:
        size = SPLITS[split][0]
        candidates = set(stats.index[eligible & regions[region]]) - used
        available[split] = len(candidates)
        if len(candidates) < size:
            raise ValueError(f"Only {len(candidates)} eligible IDs for {split}")
        rank = lambda v: sha256(f"noaa-v1:{v}".encode()).digest()
        ids = sorted(candidates, key=rank)[:size]
        used.update(ids)
        selected[split] = ids
    ids = {v for batch in selected.values() for v in batch}
    subset = valid.loc[valid.mmsi.isin(ids), ["mmsi", "base_date_time", "sog"]]
    tracks = {key: chunk for key, chunk in subset.sort_values(["mmsi", "base_date_time"]).groupby("mmsi")}
    evidence = {}
    for split, keys in selected.items():
        evidence[split] = [encode(tracks[v].base_date_time, tracks[v].sog) for v in keys]
    return evidence, dict(start=start, hours=hours, input_rows=len(frame), valid_rows=len(valid),
                          eligible_before_draw=available)


def rebuild(folder, output):
    sources = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))
    folder.mkdir(exist_ok=True, parents=True)
    used, rows, audit = set(), {}, []
    for days, batches in (
        (("2026-01-14", "2026-01-15", "2026-01-16"),
         (("worker", "east_gulf"), ("manager", "east_gulf"), ("validation", "east_gulf"),
          ("winter", "east_gulf"), ("pacific", "pacific"))),
        (("2026-06-17", "2026-06-18", "2026-06-19"), (("summer", "east_gulf"),)),
        (("2024-01-17",), (("historical", "all"),)),
    ):
        print("Indexing", days, flush=True)
        frame = direct(folder, sources["official"]) if len(days) == 1 else cleaned(folder, sources["cleaned"], days)
        selected, stats = select(frame, days[0], 3 if len(days) == 1 else 72, batches, used)
        del frame
        rows.update(selected)
        audit.append(stats)
    if len(used) != sum(x[0] for x in SPLITS.values()):
        raise ValueError("MMSI overlap")
    directory = output / "cases"
    directory.mkdir(parents=True, exist_ok=False)
    number = 0
    for split, records in rows.items():
        with (directory / f"{split}.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(HEADER)
            for record in records:
                number += 1
                writer.writerow([split, number, SPLITS[split][1], *record])
    (directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rebuild(args.scratch, args.output)
