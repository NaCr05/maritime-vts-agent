"""Independent, post-development NOAA windows with two-prefix stability checks."""
import argparse
from base64 import b64encode
from collections import Counter
from email.parser import BytesHeaderParser
from hashlib import md5, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from ..exchange.source import BASE
from ..stream.prepare import _minutes, LENGTH
from . import data

# ETag, object length and whole-object Content-MD5 pinned before decoding.
PINS = {
    "2026-07-08": ("0x8DF54A0D4379709", 307212578, "AMl/PlLIgFF6SmPc2uwZLA=="),
    "2026-08-23": ("0x8DF54A0DA97994E", 242215551, "uu0QzYY/3mL0PB+m9Xgr2g=="),
    "2026-09-10": ("0x8DF54A0D7EE71E8", 301130717, "yf7GFtV/qKLsHPuvzqSKQw=="),
}
DAYS = tuple(PINS)
MIB = 1024 ** 2
SIZES = (72, 88, 104, 120, 136)
START, STOP, BUFFER = 60, 300, 30
LAST = (STOP - LENGTH) // 10
END = STOP + BUFFER


def validate(day, index, content, headers):
    tag, length, checksum = PINS[day]
    if (not 0 <= index < max(SIZES) or len(content) != MIB
            or headers.get("ETag", "").strip('"') != tag
            or headers.get("Content-Range") != f"bytes {index*MIB}-{(index+1)*MIB-1}/{length}"
            or headers.get("x-ms-blob-content-md5") != checksum
            or headers.get("Content-MD5") != b64encode(md5(content).digest()).decode()):
        raise ValueError(f"Invalid NOAA range or metadata for {day} part {index}")


def block(directory, day, index):
    path = directory / f"{day}.{index:03}"
    meta = path.with_name(path.name + ".head")
    if path.exists() and meta.exists():
        content = path.read_bytes()
        header = meta.read_bytes().strip().split(b"\r\n\r\n")[-1]
        if header.startswith(b"HTTP/"):
            header = header.split(b"\n", 1)[1]
        validate(day, index, content, BytesHeaderParser().parsebytes(header))
    else:
        request = Request(BASE.format(year=day[:4], day=day), headers={
            "If-Match": f'"{PINS[day][0]}"', "Range": f"bytes={index*MIB}-{(index+1)*MIB-1}",
            "x-ms-range-get-content-md5": "true", "x-ms-version": "2022-11-02"})
        with urlopen(request, timeout=180) as response:
            content = response.read(MIB + 1)
            validate(day, index, content, response.headers)
            meta.write_bytes(response.headers.as_bytes())
            path.write_bytes(content)
    return content


def _window(day, vessel, minutes, speeds, lat, lon):
    from ..exchange.ingest import REGIONS
    from ..stream.data import encode

    # As in preference, screen from a hash-selected tick, here within four hours.
    key = sha256(f"asymmetric-start:{day}:{vessel}".encode()).digest()
    first = START // 10 + int.from_bytes(key[:4], "big") % 14
    for tick in range(first, LAST + 1):
        start = 10 * tick
        left, right = minutes.searchsorted([start, start + 10])
        if right - left < 4 or not np.any(speeds[left:right] >= 2):
            continue
        y, x = lat[right - 1], lon[right - 1]
        for region, (south, north, west, east) in REGIONS.items():
            if south <= y <= north and west <= x <= east:
                zone = f"N{int(y // 4) * 4:02}W{-int(x // 4) * 4:03}"
                trace = np.full(LENGTH, -1, dtype=np.int16)
                ix = slice(left, minutes.searchsorted(start + LENGTH))
                trace[minutes[ix] - start] = np.rint(speeds[ix] * 10)
                return vessel, zone, tick + 1, "".join(map(encode, trace.tolist())), region
        break
    return None


def extract(frame, day, cutoff):
    """Compare complete rows at two cutoffs before using a partial UTC day."""
    origin = pd.Timestamp(day, tz="UTC")
    minutes = (frame.base_date_time.to_numpy() - origin.to_datetime64()) // np.timedelta64(1, "m")
    ix = np.flatnonzero((minutes >= START) & (minutes < END))
    subset, split = frame.iloc[ix], ix.searchsorted(cutoff)
    before, after = {}, {}
    for vessel, times, *_ in _minutes(subset.iloc[:split], origin):
        before[vessel] = set(times.tolist())
    rows = []
    for vessel, times, speeds, lat, lon in _minutes(subset, origin):
        after[vessel] = set(times.tolist())
        record = _window(day, vessel, times, speeds, lat, lon)
        if record is not None:
            rows.append(record)

    def counts(panel):
        totals = Counter(t for stamps in panel.values() for t in stamps)
        return [totals[t] for t in range(START, END)]

    diff = sum(sum(t < STOP for t in before.get(v, set()) ^ after.get(v, set()))
               for v in before.keys() | after.keys())
    full = counts(after)
    n = int((minutes[ix] < STOP).sum())
    return rows, dict(check_minute_vessels=counts(before), minute_vessels=full,
                      late_rate=int((minutes[ix[split:]] < STOP).sum()) / max(1, n),
                      changed_rate=diff / max(1, sum(full[:STOP-START])))


def admissible(audit):
    for k in ("check_minute_vessels", "minute_vessels"):
        counts = audit[k]
        if len(counts) != END - START or min(counts) < max(500, .4 * np.median(counts)):
            return False
    return 0 <= audit["late_rate"] <= .02 and 0 <= audit["changed_rate"] <= .02


def candidates(directory, day):
    from ..exchange.ingest import _read

    history = []
    for count in SIZES:
        raw = b"".join(block(directory, day, i) for i in range(count))
        frame, cutoff = _read(raw)
        rows, audit = extract(frame, day, cutoff)
        del frame
        history.append(dict(mib=count, sha256=sha256(raw).hexdigest(), **audit))
        del raw
        if admissible(audit):
            return rows, history
        print("Insufficient prefix", day, count, flush=True)
    raise ValueError(f"NOAA coverage unstable on {day}")


def prepare(scratch, output=data.DATA, *, blocks=None):
    excluded, _ = data._development(scratch, output)
    blind = data._read(output / "blind.json")
    extra = scratch / data.BLIND_IDS
    private = set(data._read(extra))
    if (data.digest(extra) != blind["identities_sha256"] or len(private) != blind["distinct_panel_ids"]
            or private & excluded or blind["lock_sha256"] != data.digest(output.parent / "lock.json")):
        raise ValueError("Changed blind exclusions or protocol")
    excluded.update(private)
    destination = output / "forward.json"
    if destination.exists() or any((output / f"{day}.csv").exists() for day in DAYS):
        raise FileExistsError(destination)
    blocks = scratch / "noaa" if blocks is None else blocks
    if blocks.resolve().is_relative_to(output.resolve()):
        raise ValueError("Raw blocks must be outside the archive")
    blocks.mkdir(exist_ok=True, parents=True)
    prior, panels = set(), {}
    with TemporaryDirectory(dir=scratch) as tmp:
        for day in DAYS:
            records, history = candidates(blocks, day)
            ids, meta = data.panel(records, day, excluded, prior, Path(tmp),
                                   source_sha=history[-1]["sha256"])
            prior.update(ids)
            panels[day] = dict(meta, coverage=history, source=PINS[day])
            print("Forward sample", day, len(ids), history[-1]["mib"], flush=True)
        for day in DAYS:
            with (output / f"{day}.csv").open("xb") as f:
                f.write((Path(tmp) / f"{day}.csv").read_bytes())
    data._write(destination, dict(panels=panels, base=BASE, excluded_ids=len(excluded),
                                  blind_sha256=data.digest(output / "blind.json"),
                                  distinct_panel_ids=len(prior)))


def load(day, directory=data.DATA):
    audit = data._read(directory / "forward.json")
    blind = data._read(directory / "blind.json")
    panels = audit["panels"]
    if (set(panels) != set(DAYS) or day not in DAYS or audit["base"] != BASE
            or audit["blind_sha256"] != data.digest(directory / "blind.json")
            or audit["excluded_ids"] != blind["excluded_ids"] + blind["distinct_panel_ids"]
            or audit["distinct_panel_ids"] != sum(p["selected"] for p in panels.values())):
        raise ValueError("Invalid Q3 archive")
    info = panels[day]
    history = info["coverage"]
    if (not history or info["source"] != list(PINS[day]) or not admissible(history[-1])
            or any(admissible(item) for item in history[:-1])
            or tuple(r["mib"] for r in history) != SIZES[:len(history)]):
        raise ValueError("Invalid prefix audit")
    records = data.read_panel(directory / f"{day}.csv", day, info, history[-1]["sha256"])
    if not all(START // 10 < r.arrival <= LAST + 1 for r in records):
        raise ValueError("Outside Q3 window")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=data.DATA)
    args = parser.parse_args()
    prepare(args.scratch, args.output)
