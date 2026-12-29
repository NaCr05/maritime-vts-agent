"""No network access or blind records in the coverage and admission tests."""
from base64 import b64encode
from hashlib import md5

import numpy as np
import pandas as pd
import pytest

from src.agent_rl.asymmetric import forward as f


def test_transport_verifies_object_and_range_on_cache_hits(tmp_path, monkeypatch):
    data = b"abc"
    monkeypatch.setattr(f, "MIB", len(data))
    monkeypatch.setattr(f, "PINS", {"day": ("tag", 20, "whole")})
    headers = {"Content-MD5": b64encode(md5(data).digest()).decode(),
               "ETag": '"tag"', "x-ms-blob-content-md5": "whole", "Content-Range": "bytes 3-5/20"}
    (tmp_path / "day.001").write_bytes(data)
    for separator in ("\n", "\r\n"):
        head = separator.join(f"{k}: {v}" for k, v in headers.items())
        (tmp_path / "day.001.head").write_bytes(head.encode())
        assert f.block(tmp_path, "day", 1) == data
    for field in headers:
        with pytest.raises(ValueError):
            f.validate("day", 1, data, {**headers, field: "bad"})
    with pytest.raises(ValueError):
        f.validate("day", 1, b"xxx", headers)


def test_coverage_requires_both_cutoffs_and_checks_buffer_and_churn():
    counts = [1500] * (f.END - f.START)
    audit = dict(check_minute_vessels=counts, minute_vessels=counts, late_rate=.02, changed_rate=.02)
    assert f.admissible(audit)
    for key in ("late_rate", "changed_rate"):
        assert not f.admissible(dict(audit, **{key: .0201}))
    for key in ("check_minute_vessels", "minute_vessels"):
        assert not f.admissible(dict(audit, **{key: counts[:-1] + [590]}))
        assert not f.admissible(dict(audit, **{key: counts[:-1]}))


def test_prefix_conflicting_duplicate_can_erase_observation():
    day = "2001-01-01"
    stamps = pd.Timestamp(day) + pd.to_timedelta([60, 61, 62, 61, 63, 330], unit="m")
    frame = pd.DataFrame(dict(base_date_time=stamps, latitude=28., longitude=-89.,
                               mmsi=310000000, sog=4.))
    records, audit = f.extract(frame, day, 3)
    assert not records
    assert audit["check_minute_vessels"][:4] == [1, 1, 1, 0]
    assert audit["minute_vessels"][:4] == [1, 0, 1, 1]
    assert audit["late_rate"] == pytest.approx(2 / 5)
    assert audit["changed_rate"] == pytest.approx(2 / 3)


def test_staggered_admission_ignores_unobserved_tail():
    m = np.arange(60, 300)
    def sample(minutes):
        return f._window("day", 311111111, minutes, np.full(len(minutes), 5.),
                         np.full(len(minutes), 28.), np.full(len(minutes), -89.))
    full = sample(m)
    assert 7 <= full[2] <= 23
    short = sample(m[m < 10 * full[2]])
    assert full[:3] == short[:3] and short[3][10:] == "." * 70
    assert sample(m[m >= 230]) is None
