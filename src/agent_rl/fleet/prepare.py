"""Rebuild vessel-disjoint fleet panels from pinned daily NOAA AIS mirror files."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..hierarchical.data import DATA as SOURCES
from ..hierarchical.prepare import cleaned, digest
from ..stream.data import Case, _rank, encode, load
from ..stream.prepare import BIN, DATES, LENGTH, _minutes, _region, extract

# LFS SHA-256 at the same mirror revision as docs/hierarchical/sources.json.
FILES = {
    "ais-2026-06-23.parquet": "cec409ef047243ee1ae12449749d05c9160899162090d482856ce062b94cdf0d",
    "ais-2026-06-26.parquet": "3bca4b8650b7dc066393b44a3b6e00f98d880d807546c34effac66c777ce4de7",
    "ais-2026-06-29.parquet": "b7e1c4b263ea14ddc7c59be7ead3cfb1fc87ac04045d5dd071ab2607f210bc61",
}
DAYS = ("2026-06-23", "2026-06-26", "2026-06-29")
PER_DAY = 720
JANUARY = ("train", "validation", "winter", "pacific")


def january_ids(records, published):
    """Recover IDs only in memory. Abort if even one archived minute differs."""
    pools = {"east_gulf": {}, "pacific": {}}
    for vessel, region, _, trace in records:
        pools[region][vessel] = trace
    seen = set()
    for split in JANUARY:
        pool = pools["pacific" if split == "pacific" else "east_gulf"]
        vessels = sorted(pool.keys() - seen, key=_rank)[:len(published[split])]
        for vessel, case in zip(vessels, published[split], strict=True):
            if "".join(map(encode, pool[vessel])) != case.minutes:
                raise ValueError(f"January reconstruction mismatch in {split} at {case.case_id}")
        seen.update(vessels)
    return seen


def daily(frame, day):
    """First qualifying 10-minute block only. The entire window must fit this UTC day."""
    start = pd.Timestamp(day, tz="UTC")
    for vessel, times, speeds, lat, lon in _minutes(frame, start):
        bins = times // BIN
        count = np.bincount(bins)
        moving = np.bincount(bins[speeds >= 2], minlength=len(count))
        eligible = np.flatnonzero((count >= 4) & (moving > 0))
        if not len(eligible) or eligible[0] > (24 * 60 - LENGTH) // BIN:
            continue
        first = int(eligible[0])
        last = bins.searchsorted(first, side="right") - 1
        # The earlier January geography includes both coasts.
        region = _region(lat[last], lon[last], january=True)
        if region:
            offsets = times - first * BIN
            keep = (offsets >= 0) & (offsets < LENGTH)
            minutes = np.full(LENGTH, -1, dtype=np.int16)
            minutes[offsets[keep]] = np.rint(speeds[keep] * 10)
            yield vessel, region, "".join(map(encode, minutes.tolist()))


def panel(records, day, january, earlier, output):
    candidates = {v: (region, minutes) for v, region, minutes in records}
    available = candidates.keys() - january - earlier
    if len(available) < PER_DAY:
        raise ValueError(f"Too few disjoint vessels for {day}")

    def rank(vessel):
        return sha256(f"fleet-v1:{day}:{vessel}".encode()).digest()

    chosen = sorted(available, key=rank)[:PER_DAY]
    path = output / f"{day}.csv"
    counts = Counter()
    observed = 0
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case_id", "minutes"])
        for i, vessel in enumerate(chosen, len(earlier) + 1):
            region, minutes = candidates[vessel]
            case = Case(f"f{i:05}", minutes)
            writer.writerow([case.case_id, case.minutes])
            counts[region] += 1
            observed += LENGTH - minutes.count(".")
    stats = dict(candidates=len(candidates), excluded_january=len(candidates.keys() & january),
                 excluded_earlier_days=len(candidates.keys() & earlier), available=len(available),
                 selected=len(chosen), regions=dict(counts), observed_minutes=observed,
                 source_sha256=FILES[f"ais-{day}.parquet"], csv_sha256=digest(path))
    return set(chosen), stats


def prepare(scratch, output):
    if output.exists():
        raise FileExistsError(output)
    source = json.loads((SOURCES / "sources.json").read_text(encoding="utf-8"))["cleaned"]
    source["files"].update(FILES)
    published = load()
    january = january_ids(extract(scratch, "january"), published)
    output.mkdir(parents=True, exist_ok=False)
    earlier, panels = set(), {}
    for day in DAYS:
        frame = cleaned(scratch, source, (day,))
        chosen, stats = panel(daily(frame, day), day, january, earlier, output)
        panels[day] = dict(rows=len(frame), **stats)
        earlier.update(chosen)
        del frame
    originals = {date: source["files"][f"ais-{date}.parquet"] for date in DATES["january"]}
    audit = dict(base=source["base"], january_sha256=originals,
                 verified_january={s: len(published[s]) for s in JANUARY},
                 distinct_panel_ids=len(earlier), panels=panels)
    with (output / "audit.json").open("x", encoding="utf-8") as f:
        print(json.dumps(audit, indent=2), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.scratch, args.output)
