"""No future identities may enter the pre-gate private roster."""
from pathlib import Path

import pytest

from src.agent_rl.scheduling import history

prior = history.prior


def test_only_development_admissions_covered():
    dev = history.manifest()
    assert history.DAYS == prior.TRAIN + prior.VALID
    assert len(history.DAYS) == 8 and max(history.DAYS) == "2026-03-21"
    assert dev["distinct_ids"] == 17733
    assert not (prior.DATA / history.EXCLUSIONS).exists()


def test_private_storage_only():
    root = Path(history.__file__).resolve().parents[3]
    with pytest.raises(ValueError, match="outside"):
        history.rebuild(root / "example")
    with pytest.raises(ValueError, match="outside"):
        history.load(root)


@pytest.fixture
def study(tmp_path, monkeypatch):
    masks = prior._read(prior.DATA / prior.MASKS)
    reference = tmp_path / "expected"
    prior._write(reference, list(range(8)))
    calls = []

    def reconstruct(day, scratch, earlier, folder, mirror):
        calls.append(day)
        earlier.add(history.DAYS.index(day))
        return masks.get(day, "1")

    monkeypatch.setattr(prior, "_rebuild", reconstruct)
    monkeypatch.setattr(history, "manifest", lambda: dict(
        identities_sha256=prior.digest(reference), distinct_ids=8))
    return tmp_path / "private", calls, reference


def test_reconstruction_stops_after_validation(study):
    scratch, calls, _ = study
    assert history.rebuild(scratch) == history.load(scratch) == set(range(8))
    assert calls == list(history.DAYS)
    assert list(scratch.iterdir()) == [scratch / history.EXCLUSIONS]
    (scratch / history.EXCLUSIONS).write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        history.load(scratch)


def test_reconstruction_never_commits_partial_ids(study):
    scratch, _, reference = study
    reference.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        history.rebuild(scratch)
    assert not list(scratch.iterdir())


def test_rebuild_detects_shifted_training_mask(tmp_path, monkeypatch):
    masks = prior._read(prior.DATA / prior.MASKS)

    def shifted(day, *args):
        return masks[day][::-1]

    monkeypatch.setattr(prior, "_rebuild", shifted)
    with pytest.raises(ValueError, match="training identities"):
        history.rebuild(tmp_path)
