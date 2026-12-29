"""Operating-point diagnostics on frozen scores, with background traffic."""
import json

import numpy as np
import pytest

from src.agent_rl.scheduling.recall import at_recall, fixed


def test_shared_boundary_and_operational_results_are_distinct():
    # Three of five primary positives exceed .3, two tie. The target needs
    # another 1.5 positives, so every vessel scoring .3 gets weight .75.
    scores = np.array([1., .9, .6, .3, .3, .3, .7, .1, .9, .3, .3, .5, 0])
    labels = np.array([1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0], dtype=bool)
    mask = np.arange(len(scores)) < 8
    matched = at_recall(scores, labels, mask)
    assert json.loads(json.dumps(matched, allow_nan=False)) == dict(
        threshold=.3, tie=.75, tp=4.5, fp=1.75, bg_tp=1.75, bg_fp=1.75)
    actual = fixed(scores, labels, mask, .3)
    assert actual == dict(threshold=.3, tie=1, tp=5, fp=2, bg_tp=2, bg_fp=2)
    assert at_recall(scores, labels, mask, 1) == actual
    swapped = fixed(scores, labels, ~mask, .3)
    assert swapped == dict(threshold=.3, tie=1, tp=2, fp=2, bg_tp=5, bg_fp=2)
    assert at_recall(scores[::-1], labels[::-1], mask[::-1]) == matched


def test_nonprimary_examples_cannot_move_the_threshold():
    scores = np.array([.1, .4, .8, .6, .2, .9])
    mask = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    labels = np.array([1, 1, 0, 1, 0, 0], dtype=bool)
    assert at_recall(scores, labels, mask, .5) == dict(
        threshold=.4, tie=1, tp=1, fp=1, bg_tp=1, bg_fp=1)
    scores[2:] = 0
    assert at_recall(scores, labels, mask, .5) == dict(
        threshold=.4, tie=1, tp=1, fp=0, bg_tp=0, bg_fp=0)
    assert at_recall(scores, labels, ~mask, .5) == dict(
        threshold=0., tie=.5, tp=.5, fp=1, bg_tp=2, bg_fp=.5)


def test_fractional_all_tied_and_no_background():
    scored = np.ones(3, dtype=bool)
    labels = np.array([True, False, False])
    assert at_recall(np.zeros(3), labels, scored, .25) == dict(
        threshold=0., tie=.25, tp=.25, fp=.5, bg_tp=0., bg_fp=0.)
    assert fixed(np.ones(3), labels, scored, 1)["tp"] == 1


def test_recall_at_integral_count_avoids_false_positive_plateau():
    scores = np.r_[np.ones(14), np.zeros(86), .5]
    labels = np.arange(101) < 100
    matched = at_recall(scores, labels, np.ones(101, bool), .14)
    assert matched["threshold"] == 1 and matched["tp"] == 14 and matched["fp"] == 0


def test_no_primary_positives():
    rows = ([.5, .7], [True, False], [False, True])
    with pytest.raises(ValueError, match="scored positive"):
        at_recall(*rows)
    assert fixed(*rows, .7)["fp"] == 1


def test_invalid_inputs():
    for args in (([], [], []), ([[.5]], [True], [True]), ([.5], [True], [True, True]),
                 ([.5], [True, False], [True]), ([.5], [1], [True]), ([.5], [True], [1]),
                 *[([x], [True], [True]) for x in (np.nan, np.inf, -.1, 1.01, "0")]):
        with pytest.raises(ValueError):
            at_recall(*args)
        with pytest.raises(ValueError):
            fixed(*args, .5)
    for value in (np.nan, np.inf, -.1, 1.01, True, [.5]):
        with pytest.raises(ValueError):
            at_recall([.4], [True], [True], value)
        with pytest.raises(ValueError):
            fixed([.4], [True], [True], value)
    with pytest.raises(ValueError):
        at_recall([.4], [True], [True], 0)
