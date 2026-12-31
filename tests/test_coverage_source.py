from base64 import b64encode
from hashlib import md5, sha256
import numpy as np
import pandas as pd
import pytest

from src.agent_rl.coverage import data as d
from src.agent_rl.traffic import prior


def sample(day):
    stamps = pd.date_range(day,periods=1440,freq="min",tz="UTC")
    return pd.DataFrame(dict(mmsi=np.repeat([211000001,211000002],1440),
                             base_date_time=stamps.append(stamps),longitude=-75.,
                             latitude=36.,sog=4.))


def test_forward_dates_and_whole_file(monkeypatch,tmp_path):
    d.check_dates()
    assert max(d.DEV) < min(d.DAYS) and len(d.PLANNED) == 12
    assert len(d.DAYS) == 11 and set(d.PLANNED)-set(d.DAYS) == {"2026-07-03"}
    with pytest.raises(d.CoverageError):
        d.check_coverage(d.REJECTED["2026-07-03"]["coverage"])
    assert len({k[:7] for k in d.TRAIN}) == 8
    f = tmp_path/"fake"
    f.write_bytes(b"abcdef")
    day = d.TRAIN[0]
    monkeypatch.setitem(d.PINS,day,[6,b64encode(md5(b"abcdef",usedforsecurity=False).digest()).decode(),"etag"])
    assert d.verify_file(f,day) == sha256(b"abcdef").hexdigest()
    f.write_bytes(b"abcdeg")
    with pytest.raises(ValueError,match="NOAA"):
        d.verify_file(f,day)


def test_full_utc_day_and_leave_one_out():
    day = d.TRAIN[0]
    frame = sample(day)
    rows,x,cov = d.extract(frame,day)
    assert len(rows) == 2 and x.shape == (2,8)
    assert (x[:,1] == 255).all() and (x[:,3] == 0).all()
    assert (x[:,0] == round(np.log(2)/6*255)).all()
    assert cov["vessel_minutes"] == 2880 and not cov["missing"]
    frame.loc[0,"base_date_time"] -= pd.Timedelta(seconds=1)
    with pytest.raises(ValueError,match="UTC"):
        d.extract(frame,day)


def test_conflict_gap_preserved_and_large_gap_rejected():
    day = d.TRAIN[0]
    frame = sample(day)
    repeated = pd.concat([frame, frame.iloc[[123,1440+123]]])
    _,_,cov = d.extract(repeated,day)
    assert cov["missing"] == [123] and cov["vessel_minutes"] == 2878
    with pytest.raises(ValueError,match="coverage"):
        d.extract(frame.drop(index=[i+j for i in (0,1440) for j in range(31)]),day)


def test_private_history_only_changes_labels(tmp_path):
    day = d.TRAIN[0]
    rows,x,cov = d.extract(sample(day),day)
    dest = tmp_path/"copy"
    dest.mkdir()
    a = d.publish(day,"0"*64,rows,x,cov,set(),tmp_path)
    b = d.publish(day,"0"*64,rows,x,cov,{rows[0][0]},dest)
    assert (a["scored"],b["scored"],b["repeats"]) == (2,1,1)
    assert a["context_sha256"] == b["context_sha256"]
    frames = []
    for path,meta in ((tmp_path,a),(dest,b)):
        f = path/f"{day}.csv"
        assert not any(str(row[0]) in f.read_text() for row in rows)
        frames.append(prior.prepare(d._read_panel(f,day,meta)))
    for attr in ("observed","detail","arrival"):
        assert np.array_equal(getattr(frames[0],attr),getattr(frames[1],attr))


def test_refuse_bad_lock_before_private_or_blind_reads(tmp_path,monkeypatch):
    monkeypatch.setattr(d,"DATA",tmp_path/"cases")
    monkeypatch.setattr(d,"stamp",lambda _: {"frozen":"expected"})
    with pytest.raises(ValueError,match="lock"):
        d.prepare(tmp_path/"files","blind","wrong")


def test_reject_mismatched_azure_range_or_version(monkeypatch):
    from docs.coverage import download
    day = d.TRAIN[0]
    payload = b"sample"
    checksum = b64encode(md5(payload,usedforsecurity=False).digest()).decode()
    monkeypatch.setitem(d.PINS,day,[6,checksum,"tag"])
    headers = {"ETag":'"tag"', "Content-Range":"bytes 0-5/6",
               "x-ms-blob-content-md5":checksum, "Content-MD5":checksum}
    download.validate(day,0,payload,headers)
    for name in headers:
        with pytest.raises(ValueError,match="range"):
            download.validate(day,0,payload,{**headers,name:"different"})


def test_admission_order_crossing_ten_thousand(tmp_path):
    # The predictor sorts IDs as strings, so rank 10000 belongs next to rank 1000.
    day = d.TRAIN[0]
    rows = [(i,"N36W076",7,"2"*80,"east") for i in range(10000)]
    x = (np.arange(10000*8).reshape(10000,8) % 251).astype(np.uint8)
    d.publish(day,"0"*64,rows,x,{},set(),tmp_path)
    with (tmp_path/"context"/f"{day}.csv").open() as f:
        reader = d.csv.reader(f)
        next(reader)
        data = list(reader)
    names = [r[0] for r in data]
    assert names == sorted(names)
    for case,*values in data:
        assert list(map(int,values)) == list(x[int(case[9:])-1])
