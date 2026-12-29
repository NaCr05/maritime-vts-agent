"""Secondary analysis by arrival count. Run on the benchmark's local paths.csv."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import groupby
from operator import itemgetter
from pathlib import Path

METHODS = ("risk_sl", "priority_sl", "veto", "local", "residual")


def traffic(records):
    """Count entrants over (t - 60 min, t], including simultaneous arrivals."""
    counts = Counter(records.values())
    return {vessel: "busy" if sum(counts[zone, t] for t in range(now - 5, now + 1)) >= 4
            else "light" for vessel, (zone, now) in records.items()}


def timeline(day, task, profile, ships, samples):
    """First matched refill interval that moves a call to another ship later.

    Compare only the first different query in a zone, so the two policies
    start the interval with the same history. Never filter on a label or loss.
    """
    capacity, period = {"tight": (1, 6), "medium": (2, 3)}[profile]
    streams = defaultdict(list)
    for (seed, tape, ship), pair in samples.items():
        zone, now = ships[ship]
        streams[seed, tape, zone].append((now, ship, pair))
    for (seed, tape, zone), group in sorted(streams.items()):
        if all(p["local"][1] == p["residual"][1] for _, _, p in group):
            continue
        calls = [defaultdict(list), defaultdict(list)]
        active = [Counter(), Counter()]
        for now, ship, pair in sorted(group):
            for i, name in enumerate(("local", "residual")):
                t = now
                for action in pair[name][1]:
                    if action == "Q":
                        calls[i][t].append(ship[-4:])
                    else:
                        active[i][t] += 1
                        t += 1
        different = [t for t in sorted(calls[0].keys() | calls[1].keys())
                     if calls[0][t] != calls[1][t]]
        if not different:
            continue
        first = different[0]
        start = first - first % period
        end = min(start + period, 143)
        dropped = set(calls[0][first]) - set(calls[1][first])
        if len(calls[0][first]) <= len(calls[1][first]) or not any(
                set(calls[1][t]) - set(calls[0][t]) - dropped for t in range(first + 1, end)):
            continue
        left = [capacity, capacity]
        for t in range(end):
            row = dict(day=day, task=task, profile=profile, seed=seed, tape=tape, zone=zone, utc=t)
            for i, name in enumerate(("local", "residual")):
                if t % period == 0:
                    left[i] = min(capacity, left[i] + 1)
                row[name + "_active"] = active[i][t]
                row[name + "_before"] = left[i]
                row[name + "_ships"] = " ".join(calls[i][t])
                left[i] -= len(calls[i][t])
                if left[i] < 0:
                    raise ValueError("Invalid balance")
            if t >= start:
                yield row
        return


def measure(day, task, profile, rows, examples):
    ships, samples = {}, {}
    for row in rows:
        name = row[3]
        if name not in METHODS:
            continue
        seed, tape, zone, ship, now = row[4:9]
        location = zone, int(now)
        if ships.setdefault(ship, location) != location:
            raise ValueError("Changed location")
        paired = samples.setdefault((seed, tape, ship), {})
        if name in paired:
            raise ValueError("Duplicate trajectory")
        paired[name] = (round(float(row[14]) * 100), row[18])
    band = traffic(ships)
    if not ships or any(len(p) != len(METHODS) for p in samples.values()):
        raise ValueError("Incomplete comparison")
    examples.extend(timeline(day, task, profile, ships, samples))
    for label, size in sorted(Counter(band.values()).items()):
        costs = Counter()
        changes = Counter()
        for (_, _, ship), p in samples.items():
            if band[ship] != label:
                continue
            for name, (cost, _) in p.items():
                costs[name] += cost
            a, b = p["local"][1], p["residual"][1]
            changes.update(rows=1, paths=int(a != b), calls=int(a.count("Q") != b.count("Q")),
                           alerts=int(a[-1] != b[-1]))
        n = changes["rows"]
        if n != size * 15:
            raise ValueError("Expected all 15 paired runs")
        yield dict(day=day, task=task, profile=profile, load=label, cases=size, **changes,
                   **{name: round(costs[name] / (100 * n), 8) for name in METHODS})


def analyze(source, output):
    results, examples = [], []
    schedule = output.with_name("timeline.csv")
    if schedule == output or output.exists() or schedule.exists():
        raise FileExistsError("Choose a fresh traffic output and timeline.csv")
    with source.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        columns = next(reader)
        if (columns[:9] != "day task profile policy seed tape zone vessel arrival".split()
                or columns[14] != "loss" or columns[18] != "path"):
            raise ValueError("Unknown benchmark format")
        for key, rows in groupby(reader, itemgetter(0, 1, 2)):
            if key[2] in ("tight", "medium"):
                results.extend(measure(*key, rows, examples))
    if not results:
        raise ValueError("No constrained profiles")
    for path, records in ((output, results), (schedule, examples)):
        if records:
            with path.open("x", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(args.source, args.output)
