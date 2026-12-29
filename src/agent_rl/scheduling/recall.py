"""Score frozen decisions at an operational threshold and at equal recall.

The matched operating point uses outcome labels after the schedule has ended.
It is an offline ROC diagnostic only. Its threshold and tie fraction must never
be fed back into the classifier, scheduler or validation gate on held-out data.
"""
from math import ceil, ulp

import numpy as np


def _inputs(scores, labels, scored):
    x, y, mask = map(np.asarray, (scores, labels, scored))
    if (x.ndim != 1 or not x.size or x.shape != y.shape or x.shape != mask.shape
            or y.dtype != bool or mask.dtype != bool):
        raise ValueError("Need aligned nonempty vectors with boolean labels and scoring mask")
    if x.dtype.kind not in "fiu" or not np.all((x >= 0) & (x <= 1)):
        raise ValueError("Expected finite probability scores in [0, 1]")
    return x.astype(float, copy=False), y, mask


def _probability(value):
    x = np.asarray(value)
    if x.ndim or x.dtype.kind not in "fiu" or not 0 <= x <= 1:
        raise ValueError("Expected a probability in [0, 1]")
    return float(x)


def _counts(x, y, mask, threshold, tie):
    # One common decision rule, including for background negatives on the boundary.
    positive = np.where(x == threshold, tie, x > threshold)
    return dict(threshold=threshold, tie=tie,
                fp=positive[mask & ~y].sum().item(), tp=positive[mask & y].sum().item(),
                bg_fp=positive[~mask & ~y].sum().item(), bg_tp=positive[~mask & y].sum().item())


def fixed(scores, labels, scored, threshold):
    """Count actual predictions where the frozen score is at least threshold."""
    return _counts(*_inputs(scores, labels, scored), _probability(threshold), 1)


def at_recall(scores, labels, scored, target=0.90):
    """Return interpolated counts at exact primary recall in (0, 1].

    Only positive examples within the scoring mask determine the boundary.
    For all vessels tied at that score, count the same fraction as positive in
    expectation. Among points with the same recall, take the highest threshold.
    """
    x, y, mask = _inputs(scores, labels, scored)
    target = _probability(target)
    positives = x[mask & y]
    if not target or not positives.size:
        raise ValueError("Need positive target recall and at least one scored positive")

    goal = target * positives.size
    # A one-ulp overshoot of an integer (e.g. .14 * 100) must not admit
    # every negative between two consecutive positive scores.
    nearest = round(goal)
    if nearest and abs(goal - nearest) <= ulp(goal):
        goal = nearest
    cut = positives.size - ceil(goal)
    threshold = float(np.partition(positives, cut)[cut])
    above = np.count_nonzero(positives > threshold)
    tie = (goal - above) / np.count_nonzero(positives == threshold)
    return _counts(x, y, mask, threshold, tie)
