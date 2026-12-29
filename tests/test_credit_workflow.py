"""Exercise the credit workflow on synthetic inputs, without fitting policies."""
import csv
import json
from itertools import product

import pytest

from src.agent_rl.credit import benchmark as b


def _forbidden(*args, **kwargs):
    pytest.fail("Unexpected training or access to held-out data")


@pytest.fixture
def archive(tmp_path, monkeypatch):
    cases = tmp_path / "cases"
    cases.mkdir()
    old = {"previous": "synthetic-digest"}
    (cases / "dev.json").write_text(json.dumps({"verified_previous": old}), encoding="utf-8")
    monkeypatch.setattr(b.data, "archived", lambda: old)
    monkeypatch.setattr(b.data, "load", _forbidden)
    monkeypatch.setattr(b, "_fit", _forbidden)
    # Isolate the previous lock without mutating the real archive.
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "lock.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(b.baseline.previous, "ROOT", parent)
    monkeypatch.setattr(b.baseline.previous, "protocol", lambda folder: {"sources": {}})
    return tmp_path


def _models():
    return {(t, s): (None, None, {"task": t, "seed": s}) for t, s in product(b.TASKS, b.SEEDS)}


def test_undeclared_or_changed_protocol_rejected_before_scoring(archive, monkeypatch):
    output, lock = archive / "output", archive / "lock.json"
    with pytest.raises(FileNotFoundError):
        b.run(output, folder=archive)
    spec = b.protocol(archive)
    assert set(spec["validation_tapes"]).isdisjoint(spec["tapes"])
    stages = [spec["train"], spec["validation"], spec["dates"]]
    assert all(max(earlier) < min(later) for earlier, later in zip(stages, stages[1:]))
    monkeypatch.setattr(b, "DRAWS", b.DRAWS + 1)
    with pytest.raises(ValueError, match="changed"):
        b.save_lock(lock, archive, spec, _models())
    assert not lock.exists()
    lock.write_text(json.dumps(dict(spec, fits=[])), encoding="utf-8")
    with pytest.raises(ValueError, match="protocol"):
        b.run(output, folder=archive)
    assert not output.exists()


def test_verify_rejects_changed_weights_exclusions_and_development(archive):
    lock = archive / "lock.json"
    models = _models()
    spec = b.protocol(archive)
    b.save_lock(lock, archive, spec, models)
    with pytest.raises(FileExistsError):
        b.freeze(lock, folder=archive)
    changed = _models()
    changed[b.TASKS[0], b.SEEDS[0]][2]["seed"] = -1
    with pytest.raises(ValueError, match="signature"):
        b.verify(archive, changed)
    audit = archive / "cases/blind.json"
    audit.write_text(json.dumps({"dev_sha256": "incorrect"}), encoding="utf-8")
    with pytest.raises(ValueError, match="exclusions"):
        b.verify(archive, models)
    audit.write_text(json.dumps({"dev_sha256": spec["dev_sha256"]}), encoding="utf-8")
    assert b.verify(archive, models) is models
    (archive / "cases/dev.json").write_text('{"verified_previous": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="inputs"):
        b.verify(archive, models)


def test_smoke_only_uses_disjoint_development_records(tmp_path, monkeypatch):
    out = tmp_path / "smoke"
    seen = set()

    def synthetic(day):
        assert day in (*b.train.TRAIN, *b.train.VALID)
        return [b.data.Record(f"{day}-{i}", str(i % 2), 8, "3" * 80) for i in range(480)]

    def fit(*, smoke):
        assert smoke
        train, valid = b.train.cohorts(smoke)
        for groups in [*train, *(g for g, _ in valid)]:
            seen.update(r.case_id for group in groups for r in group)
        return _models()

    def play(groups, *_):
        for group in groups:
            for r in group:
                assert r.case_id not in seen
                label = r.zone == "0"
                yield dict(zone=r.zone, vessel=r.case_id, arrival=r.arrival, target=label,
                           alert=label, tick=0, queries=0, failures=0, loss=0., peak=1,
                           denied=0, first_query=-1, path="A" if label else "C")

    def diagnostics(panels, models, seeds, tapes):
        assert set(panels) == {"smoke"}
        assert seeds == b.SEEDS[:1] and tapes == b.TAPES[:1]
        assert all((out / name).stat().st_size for name in ("paths.csv", "summary.csv", "paired.csv"))
        yield dict(day="smoke", events=0)

    monkeypatch.setattr(b.data, "load", _forbidden)
    for module in (b.train.load, b.train.clock, b.train.tail, b.train.former):
        monkeypatch.setattr(module, "load", synthetic)
    monkeypatch.setattr(b, "_fit", fit)
    monkeypatch.setattr(b, "play", play)
    monkeypatch.setattr(b, "_diagnostics", diagnostics)
    b.run(out, folder=tmp_path, smoke=True)
    assert seen
    with (out / "summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(b.TASKS) * len(b.BUCKETS) * len(b.metrics.POLICIES)
    with pytest.raises(FileExistsError):
        b.run(out, smoke=True)


def test_rank_respects_each_error_and_resource_and_breaks_ties_by_objective():
    row = dict(fnr=.15, fpr=.21, cvar=2., loss=.4, delay=40., queries=.18)

    def rank(**changes):
        return b.train.rank(dict(row, **changes), row, "slow")

    for key in ("fnr", "fpr", "cvar", "delay", "queries"):
        assert rank() < rank(loss=.1, **{key: row[key] + .01})
    assert rank(fpr=.19, fnr=.14) < rank()
    assert rank(fnr=.16) < rank(fnr=.18, loss=.1)
    assert rank(loss=.39) < rank()


def test_restoration_rejects_a_changed_parent_before_fitting(monkeypatch):
    monkeypatch.setattr(b.baseline.previous, "protocol", lambda *_: {})
    with pytest.raises(ValueError, match="Historical protocol"):
        next(b.baseline.restore())
