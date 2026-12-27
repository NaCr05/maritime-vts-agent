"""NOAA snapshot, frozen train/test separation and end-to-end benchmark checks."""
from collections import Counter
import csv
from hashlib import sha256
import json

import pandas as pd
import pytest

from src.agent_rl.hierarchical import benchmark, data, prepare, report
from src.agent_rl.hierarchical.__main__ import main


def test_scope_matches_protocol_and_no_raw_identifiers():
    protocol = json.loads((data.DATA / "protocol.json").read_text(encoding="utf-8"))
    assert tuple(protocol["seeds"]) == benchmark.SEEDS
    assert tuple(protocol["budgets"]) == benchmark.BUDGETS
    assert tuple(map(tuple, protocol["test_tapes"])) == benchmark.TEST_TAPES
    assert protocol["train"]["failure"] == benchmark.FAILURE
    assert protocol["train"]["tape"] == benchmark.TRAIN_TAPE
    assert protocol["primary"]["split"] in data.HELD_OUT
    assert {"mmsi", "latitude", "longitude", "name", "callsign"}.isdisjoint(data.HEADER)
    scopes = data.load()
    identifiers = [x.vessels[0] for pairs in scopes.values() for x, _ in pairs]
    assert sorted(identifiers) == list(range(1, len(identifiers) + 1))
    assert len(identifiers) == 1800
    assert sum(len(scopes[k]) for k in data.HELD_OUT) == 960
    for split, pairs in scopes.items():
        assert len(pairs) == data.SPLITS[split][0]
        for a, v in pairs:
            assert (a.vessels, a.month, a.question.sizes) == (v.vessels, v.month, v.question.sizes)
            assert sum(a.question.sizes[:3]) >= (60 if split == "historical" else 240)


def test_source_selection_rejects_duplicates_invalid_speeds_and_reuse(monkeypatch):
    ids = [211000001, 211000002, 211000003, 211000004]
    frames = []
    for key in ids:
        times = pd.date_range("2024-01-17", periods=61, freq="min")
        frames.append(pd.DataFrame(dict(mmsi=key, base_date_time=times, sog=3.0)))
    frames[2]["sog"] = 102.3
    frames[3]["sog"] = 0.0
    extra = frames[1].iloc[[2]].copy()
    raw = pd.concat([*frames, extra], ignore_index=True)
    monkeypatch.setitem(prepare.SPLITS, "historical", (1, data.DIRECT))
    used = {ids[0]}
    args = "2024-01-17", 3, [("historical", "all")], used
    samples, audit = prepare.select(raw, *args)
    assert len(samples["historical"]) == 1 and samples["historical"][0][0] == 60
    assert audit["eligible_before_draw"] == {"historical": 1}
    assert used == set(ids[:2])
    with pytest.raises(ValueError, match="Only 0"):
        prepare.select(raw, *args)


def test_cache_must_match_source_hash(tmp_path):
    payload = tmp_path / "source"
    payload.write_bytes(b"abc")
    expected = sha256(b"abc").hexdigest()
    assert prepare.obtain(tmp_path, "source", "unused", expected) == payload
    payload.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        prepare.obtain(tmp_path, "source", "unused", expected)


def test_managers_fit_on_disjoint_cases(monkeypatch):
    scopes = data.load()
    pools = {k: v[:3] for k, v in scopes.items() if k in ("worker", "manager")}
    seen = []

    def capture(cases, budget):
        seen.append(tuple(c.sizes for c in cases))
        return {benchmark.SL: lambda state: state.calls[0]}

    monkeypatch.setattr(benchmark, "_fit", capture)
    _, workers, models = benchmark.train(pools, 10, (0,), paths=1)
    assert len(seen[0]) == 6 and all(len(v) == 3 for v in seen[1:])
    assert len(workers) == 3 and len(models) == 1
    assert seen[1] == tuple(c.sizes for c in benchmark._joint(pools["worker"]))


def test_smoke_replay_and_corruption(tmp_path):
    source, tables = tmp_path / "run", tmp_path / "tables"
    main(["--smoke", "--budget", "10", "--output", str(source)])
    report.save([source], tables, draws=20)
    with (tables / "summary.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert {r["policy"] for r in rows} == set(benchmark.METHODS)
    assert all(int(r["cases"]) == 15 and r["split"] == "validation" for r in rows)
    path = source / "traces.jsonl"
    records = path.read_text(encoding="utf-8").splitlines()
    raw = json.loads(records[0])
    raw["credits"] += 1
    cases = data.load()

    def consume(lines):
        path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        return list(report.verified(source, cases, {}, Counter()))

    with pytest.raises(ValueError, match="Incorrect answer"):
        consume([json.dumps(raw)])
    with pytest.raises(ValueError, match="Invalid budget"):
        consume([records[0], records[0]])
    with pytest.raises(ValueError, match="Missing policies"):
        consume(records[:1])
    with pytest.raises(ValueError, match="Missing .* case"):
        consume([])
