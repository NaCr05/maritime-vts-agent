"""The released replay inputs contain time bins and no vessel metadata."""
import json
import pytest

from src.agent_rl.stream.data import DATA, SIZES, Case, encode, load


def test_bins_and_warmup_validity():
    assert "".join(map(encode, (-1, 0, 9, 10, 19, 20, 29, 30, 79, 80, 1022))) == ".0011223344"
    for bad in (-2, 1023):
        with pytest.raises(ValueError):
            encode(bad)
    for bad in ("3" * 79, "3" * 81, "1" * 80, "4" * 3 + "." * 77, "4" * 79 + "5"):
        with pytest.raises(ValueError):
            Case("x", bad)


def test_released_streams_and_audit():
    splits = load()
    audit = json.loads((DATA / "cases" / "audit.json").read_text())
    assert {s: len(cases) for s, cases in splits.items()} == SIZES
    assert len({c.case_id for cases in splits.values() for c in cases}) == 5000
    for name, cases in splits.items():
        assert audit[name]["observed_minutes"] == sum(80 - c.minutes.count(".") for c in cases)
        assert audit[name]["selected"] == len(cases) <= audit[name]["available"]
