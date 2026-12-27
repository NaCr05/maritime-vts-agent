"""Materialize monthly AIS tool indices and split related vessels together."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from random import Random

import numpy as np

from src.ais_loader import AISLoader
from src.speed_anomaly import detect_by_vessel
from src.voyage_segmentation import segment_voyages
from .env import Case, Cell, PARTS, Question, SOURCES, catalog


@dataclass(frozen=True)
class Month:
    vessel: int
    month: str
    sizes: tuple[int, ...]
    events: dict[str, tuple[int, ...]]


def _events(data, source):
    if source == "speed_alerts":
        alerts = detect_by_vessel(data, include_source_index=True)
        flagged = np.zeros(len(data), dtype=bool)
        flagged[alerts.source_index.to_numpy(dtype=int)] = True
        return flagged
    if source == "speed_at_least_10":
        return (data.sog >= 10).to_numpy()
    if source == "sampling_gaps":
        return (data.time.diff().dt.total_seconds() >= 1800).to_numpy()
    if source == "low_speed_points":
        return (data.sog < 0.5).to_numpy()
    if source not in ("voyage_samples", "voyage_legs"):
        raise ValueError("Unknown AIS index")
    hit = np.zeros(len(data), dtype=bool)
    for trip in segment_voyages(data).itertuples():
        inside = data.time.between(trip.start_time, trip.end_time).to_numpy()
        if source == "voyage_samples":
            hit |= inside
        else:
            hit[1:] |= inside[:-1] & inside[1:]
    return hit


class LocalTools:
    """On-demand tool backend. Only public scope, never precomputed case events.

    Caches are scoped to one question. Hits cost the same as uncached reads.
    """

    def __init__(self, ais_query, case):
        self.question = case.question
        self._ais = ais_query
        self._vessels = case.vessels
        self._month = case.month
        self._frames = {}
        self._signals = {}

    def _frame(self, lane):
        vessel = self._vessels[lane if self.question.kind == "compare" else 0]
        if vessel not in self._frames:
            df = self._ais.get_trajectory(vessel, month=self._month).reset_index(drop=True)
            if len(df) != sum(self.question.sizes[lane * PARTS:(lane + 1) * PARTS]):
                raise ValueError("The AIS snapshot changed. Rebuild the questions")
            self._frames[vessel] = df
        return self._frames[vessel]

    def query(self, call):
        kind = self.question.kind
        if call not in catalog(kind):
            raise ValueError("Tool outside question scope")
        if call.tool == "compare_speed_ranges":
            for side in (0, 1):
                speeds = self._frame(side).sog
                for i in range(PARTS):
                    chunk = speeds.iloc[i * len(speeds) // PARTS:(i + 1) * len(speeds) // PARTS]
                    n = len(chunk)
                    bounds = (0, 0) if chunk.min() >= 0.5 else (n, n) if chunk.max() < 0.5 else (1, n - 1)
                    yield side * PARTS + i, Cell(*bounds)
            return
        source = call.source or call.tool
        lane = int(call.subject == "B") if kind == "compare" else SOURCES[kind].index(source)
        if (lane, source) not in self._signals:
            self._signals[lane, source] = _events(self._frame(lane), source)
        signal = self._signals[lane, source]
        for i in (range(PARTS) if not call.part else (call.part - 1,)):
            rows = signal[i * len(signal) // PARTS:(i + 1) * len(signal) // PARTS]
            count = int(rows.sum())
            bits = None if call.tool == "event_counts" else sum(1 << int(j) for j in np.flatnonzero(rows))
            yield lane * PARTS + i, Cell(count, count, bits)


def index_month(vessel, month, group):
    """Run the existing services on a whole vessel-month before slicing.

    The bit at offset j represents a row, not a timestamp. Tied timestamps
    remain distinct. A leg is assigned to its later endpoint.
    """
    data = group.sort_values("time", kind="stable").reset_index(drop=True)
    n = len(data)
    if n < PARTS:
        raise ValueError(f"{vessel} {month} has fewer than {PARTS} samples")
    signals = {source: _events(data, source)
               for source in dict.fromkeys(name for names in SOURCES.values() for name in names)}
    edges = [i * n // PARTS for i in range(PARTS + 1)]
    slices = list(zip(edges, edges[1:]))
    events = {
        name: tuple(int.from_bytes(np.packbits(mask[i:j], bitorder="little").tobytes(), "little")
                    for i, j in slices)
        for name, mask in signals.items()
    }
    return Month(int(vessel), str(month), tuple(j - i for i, j in slices), events)


def _reports(value, n, seed, vessel, month):
    """Two synthetic conflicting caches. Either, or neither, can be correct."""
    # Local streams keep changes to a held-out vessel from affecting training
    # reports through the variable number of draws in sample().
    rng = Random(f"ais-reports:{seed}:{vessel}:{month}")
    radius = max(2, n // 10)
    nearby = range(max(0, value - radius), min(n, value + radius) + 1)
    stale = rng.sample([x for x in nearby if x != value], 2)
    which = rng.randrange(3)
    if which < 2:
        stale[which] = value
    return tuple(stale)


def load_tasks(loader=None, *, report_seed=17):
    df = (loader or AISLoader()).all_data
    months = [index_month(v, m, group) for (m, v), group in
              df.groupby([df.time.dt.to_period("M"), "vessel_id"], sort=True)]
    tasks = []
    for month, records in groupby(months, key=lambda x: x.month):
        records = list(records)
        for record in records:
            for kind in ("anomaly", "voyage", "conflict"):
                left, right = (record.events[name] for name in SOURCES[kind])
                claims = ()
                if kind == "conflict":
                    truth = sum((x & y).bit_count() for x, y in zip(left, right))
                    claims = _reports(truth, sum(record.sizes), report_seed, record.vessel, month)
                q = Question(kind, record.sizes * 2, claims)
                tasks.append(Case((record.vessel,), month, q, left + right))
        # Choose pairs independently of speed, truth, and report contents.
        for a, b in zip(records[::2], records[1::2]):
            q = Question("compare", a.sizes + b.sizes)
            tasks.append(Case((a.vessel, b.vessel), month, q,
                              a.events["low_speed_points"] + b.events["low_speed_points"]))
    return tuple(tasks)


def components(tasks):
    """A vessel and every vessel paired with it must share a fold."""
    parent = {v: v for case in tasks for v in case.vessels}

    def root(v):
        while parent[v] != v:
            v = parent[v]
        return v

    for case in tasks:
        a, b = root(case.vessels[0]), root(case.vessels[-1])
        parent[max(a, b)] = min(a, b)
    return {v: root(v) for v in parent}


@dataclass(frozen=True)
class Fold:
    train: tuple[Case, ...]
    test: tuple[Case, ...]

    def __post_init__(self):
        train = {v for case in self.train for v in case.vessels}
        test = {v for case in self.test for v in case.vessels}
        if not train or not test or train & test:
            raise ValueError("Each fold needs nonempty, disjoint sets of vessels")


def split_tasks(tasks, split="grouped", *, n_folds=5):
    if split == "2020":
        test = tuple(x for x in tasks if x.month.startswith("2020-"))
        ships = {v for x in test for v in x.vessels}
        train = tuple(x for x in tasks if x.month < "2020" and ships.isdisjoint(x.vessels))
        return (Fold(train, test),)
    if split != "grouped":
        raise ValueError("Expected grouped or 2020")
    groups = components(tasks)
    by_component = defaultdict(list)
    for case in tasks:
        by_component[groups[case.vessels[0]]].append(case)
    # Deterministic greedy allocation by group size, with no use of outcomes.
    partitions = [[] for _ in range(n_folds)]
    for group in sorted(by_component, key=lambda g: (-len(by_component[g]), g)):
        min(partitions, key=len).extend(by_component[group])
    return tuple(Fold(tuple(x for part in partitions if part is not test for x in part), tuple(test))
                 for test in partitions)
