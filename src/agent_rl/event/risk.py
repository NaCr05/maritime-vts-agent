"""Finite-grid conformal risk control with delayed, policy-specific feedback."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from ..belief import flow as supervised
from ..concurrent.data import digest
from ..coverage import calibrate as coverage
from ..traffic.benchmark import write
from ..utility import calibrate as heads
from ..utility.flow import BINS
from ..world.data import _read

ROOT = coverage.ROOT.parent / "event"
LAG, WINDOW, MIN_CLASS = 7, 36, 64
TARGET, FPR_CAP = .90, .80
# Integer construction keeps half-millistep tie blocks on their six-decimal scores.
GRID = np.r_[1, np.arange(500, 200001, 500), np.arange(205000, 995001, 5000)] / 1_000_000
WIDTH = len(GRID)+1
BELIEFS = np.linspace(0., 1., BINS+1)


def histogram(scores, labels):
    """Rows are negatives and positives. Bin k passed exactly k thresholds."""
    scores, labels = np.asarray(scores), np.asarray(labels)
    if (scores.ndim != 1 or scores.shape != labels.shape or labels.dtype != bool
            or not np.all((scores >= 0) & (scores <= 1))):
        raise ValueError("Invalid or unsettled feedback")
    bins = GRID.searchsorted(scores, side="right") + WIDTH*labels
    return np.bincount(bins, minlength=2*WIDTH).reshape(2, WIDTH)


def _choose(counts, pos, neg):
    # CRC risk (miss+1)/(pos+1) <= 1/10, computed without a floating boundary.
    misses = counts[1, :-1].cumsum()
    limit = (pos+1)//10 - 1
    i = max(0, int(misses.searchsorted(limit, side="right"))-1)
    fn, fp = int(misses[i]), int(counts[0, i+1:].sum())
    feasible = fn <= limit and 5*(fp+1) <= 4*(neg+1)
    return float(GRID[i]), fn, fp, bool(feasible)


def _summary(counts):
    if (counts.shape != (2, WIDTH) or counts.dtype.kind not in "iu"
            or (counts < 0).any() or not counts.sum(axis=1).all()):
        raise ValueError("Invalid calibration histogram")
    neg, pos = map(int, counts.sum(axis=1))
    cut, fn, fp, feasible = _choose(counts, pos, neg)
    return dict(threshold=cut, positives=pos, negatives=neg, misses=fn, false_alarms=fp,
                corrected_fnr=(fn+1)/(pos+1), corrected_fpr=(fp+1)/(neg+1), feasible=feasible)


def initial(scores, labels):
    return _summary(histogram(scores, labels))


class Controller:
    """Instantiate once per policy, day, seed and failure tape. No cross-day state."""

    def __init__(self, init, online=True):
        if not isinstance(init, dict):
            if online or not 0 < float(init) < 1:
                raise ValueError("An inherited cutoff must be fixed and interior")
            init = dict(threshold=float(init), feasible=None)
        self.cut = float(init["threshold"])
        if not 0 < self.cut < 1:
            raise ValueError("Invalid starting cutoff")
        self.feasible = init["feasible"]
        self.online = online
        self._cold = (self.cut, self.feasible)
        self.next_tick = LAG
        self.active = False
        self.positives = self.negatives = 0
        if online:
            self._ring = [None]*WINDOW
            self._counts = np.zeros((2, WIDTH), dtype=np.int64)

    def advance(self, now, batches, scores, labels):
        """Call before any action at every UTC tick, including empty ticks.

        The terminal label of arrival t matures at t+7 even if service stopped
        immediately. Only the delivered batch is indexed in either input vector.
        """
        if now != self.next_tick:
            raise ValueError("Nonconsecutive risk clock")
        self.next_tick += 1
        if not self.online:
            return self.cut
        ids = batches[now-LAG]
        slot = now % WINDOW
        old = self._ring[slot]
        if old is None and not len(ids):
            return self.cut
        fresh = histogram(scores[ids], labels[ids]) if len(ids) else None
        if old is not None:
            self._counts -= old
        self._ring[slot] = fresh
        if fresh is not None:
            self._counts += fresh
        self.negatives, self.positives = map(int, self._counts.sum(axis=1))
        self.active = min(self.positives, self.negatives) >= MIN_CLASS
        if self.active:
            self.cut, _, _, self.feasible = _choose(self._counts, self.positives, self.negatives)
        else:
            self.cut, self.feasible = self._cold
        return self.cut


class Value:
    """Same Bayes risk reduction as utility.flow.Value for a changing cutoff."""

    def __init__(self, probabilities):
        law = np.asarray(probabilities, float)
        if (law.ndim != 3 or law.shape[1:] != (2, 9) or not (law > 0).all()
                or not np.allclose(law.sum(2), 1., atol=1e-8, rtol=0)):
            raise ValueError("Invalid reply probabilities")
        self.probabilities = law

    def expected(self, state, belief, cut):
        if not 0 < cut < 1:
            raise ValueError("Need an interior cutoff")
        b = BELIEFS[np.rint(belief*BINS).astype(int)]
        miss = b*((1-cut)/cut)
        law = self.probabilities[state]
        later = np.minimum((1-b)[:, None]*law[:, 0], miss[:, None]*law[:, 1]).sum(1)
        return .85*np.maximum(0., np.minimum(1-b, miss)-later)


def values():
    law = _read(heads.prior.ROOT/"weights"/"shared.json")["laws"]
    return {task: Value(law[task]) for task in coverage.TASKS}


def signature():
    return dict(source=digest(__file__), calibration=digest(coverage.ROOT/"calibration.json"),
                previous=digest(coverage.ROOT/"lock.json"), dates=list(coverage.data.CAL),
                inputs=coverage.data.signature(coverage.data.CAL), tape=heads.CAL_TAPE,
                grid=GRID.tolist(), lag=LAG, window=WINDOW, min_class=MIN_CLASS,
                target=TARGET, fpr_cap=FPR_CAP)


def fit():
    """Pool all vessels on the four old calibration days, with no group split."""
    models, rules = coverage.load(), coverage.read()
    _, tables, laws, *_ = models[0][0]
    cells = list(product(coverage.TASKS, coverage.PROFILES))
    counts = {k: np.zeros((2, WIDTH), dtype=np.int64) for k in cells}
    for i, date in enumerate(coverage.data.CAL):
        group = coverage.panel(date, models, rules)
        for task, profile in cells:
            _, path = supervised.rollout(group.base, task, profile, [heads.CAL_TAPE, i],
                                         tables[task], laws[task], supervised.SUPERVISED)
            scores = heads.decision(group, task, path, tables[task], "dual")
            counts[task, profile] += histogram(scores, group.base.day.labels[task])
    return {t+"-"+p: dict(histogram=x.tolist(), initial=_summary(x))
            for (t, p), x in counts.items()}


def read(folder=ROOT):
    obj = _read(folder/"risk.json")
    cells = list(product(coverage.TASKS, coverage.PROFILES))
    if obj["signature"] != signature() or set(obj["cells"]) != {t+"-"+p for t, p in cells}:
        raise ValueError("Changed risk-control inputs")
    records = {}
    for t, p in cells:
        cell = obj["cells"][t+"-"+p]
        records[t, p] = _summary(np.asarray(cell["histogram"]))
        if records[t, p] != cell["initial"]:
            raise ValueError("Changed initialization")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    folder = parser.parse_args().folder
    stamp = signature()
    cells = fit()
    if stamp != signature():
        raise ValueError("Risk-control inputs changed")
    write(folder/"risk.json", dict(signature=stamp, cells=cells))
    for key, record in read(folder).items():
        print(key, record)
