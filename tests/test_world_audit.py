"""The standalone audit must reject invalid logs, even if totals look plausible."""
import numpy as np
import pytest

from docs.world import verify


def test_consecutive_refills_and_zone_boundaries():
    # Two calls on either side of a refill pass per-period checks but would
    # need four credits. A capacity-two account can have only three.
    starts = np.array([8, 8, 9, 9])
    with pytest.raises(AssertionError, match="bucket exceeded"):
        verify.check_usage("medium", 1, starts, starts, starts.tolist(), [2] * 4)
    separate = starts + [0, 0, 145, 145]
    verify.check_usage("medium", 2, separate, separate, separate.tolist(), [2] * 4)
    with pytest.raises(AssertionError, match="peak"):
        verify.check_usage("open", 2, separate, separate, [], [1] * 4)


def test_recompute_a_failed_query_and_miss():
    row = "day slow tight world_crl 11 29 z v 7 1 0 1 1 1 4.09 1 0 0 QWC".split()
    args = ("tight", [("v", "z", "7")], {"v": 0}, np.array([7]), [True], [1], 1)
    matrix, paths = verify.check_run([row], *args)
    assert paths == ["QWC"] and matrix.tolist() == [[409, 0, 1, 1, 1]]
    for column, value in (("failures", "0"), ("loss", "4.06"), ("denied", "2")):
        bad = row.copy()
        bad[verify.HEADER.index(column)] = value
        with pytest.raises(AssertionError):
            verify.check_run([bad], *args)
