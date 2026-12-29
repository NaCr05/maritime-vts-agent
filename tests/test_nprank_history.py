"""Cumulative identity masks depend only on earlier admissions, checked at each cutoff."""
from pathlib import Path

import pytest

from src.agent_rl.nprank import history

previous = history.previous


def test_published_timeline():
    assert len(history.DAYS) == 25
    assert tuple(sorted(set(history.DAYS))) == history.DAYS
    assert history.DAYS[-1] == "2026-05-02"
    assert previous.manifest(stage="gate")["distinct_ids"] == 23427
    assert history.manifest()["distinct_ids"] == 31618
    assert not (previous.DATA / history.EXCLUSIONS).exists()


def test_reject_repository_private_paths():
    root = Path(history.__file__).resolve().parents[3]
    for action in (history.load, history.rebuild):
        with pytest.raises(ValueError, match="outside"):
            action(root)


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    scratch = tmp_path / "private"
    scratch.mkdir()
    public = tmp_path / "published"
    public.mkdir()
    monkeypatch.setattr(previous, "DATA", public)
    monkeypatch.setattr(history.development, "rebuild", lambda *_: {1, 2})
    stages = {"gate": previous.GATE[:2], "blind": previous.DAYS[:1]}
    calls = []
    ids = {stages["gate"][0]: [1, 3], stages["gate"][1]: [3, 4], stages["blind"][0]: [2, 4, 5]}

    def records(day):
        return [(i, "N24W084", 8, "4" * 80, "test") for i in ids[day]]

    seen = {1, 2}
    audits = {}
    for stage, dates in stages.items():
        start, panels = len(seen), {}
        for day in dates:
            admitted, panels[day] = previous._panel(records(day), day, seen, public)
            seen.update(admitted)
        path = public / f"{stage}.json"
        previous._write(path, sorted(seen))
        audits[stage] = dict(excluded_ids=start, panels=panels,
                             identities_sha256=previous.digest(path), distinct_ids=len(seen))

    def loaded(folder, day, mirror):
        assert folder == scratch and mirror
        calls.append(day)
        return records(day)

    monkeypatch.setattr(previous, "manifest", lambda stage: audits[stage])
    monkeypatch.setattr(previous, "_candidates", loaded)
    return scratch, audits, calls


def test_rebuild_and_reject_changed_roster(cohort):
    scratch, audits, calls = cohort
    assert history.rebuild(scratch, mirror=True) == history.load(scratch) == set(range(1, 6))
    assert calls == [day for a in audits.values() for day in a["panels"]]
    assert list(scratch.iterdir()) == [scratch / history.EXCLUSIONS]
    (scratch / history.EXCLUSIONS).write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        history.load(scratch)


@pytest.mark.parametrize("stage", ["gate", "blind"])
def test_no_partial_identity_publication(cohort, stage):
    scratch, audits, _ = cohort
    audits[stage]["identities_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="changed"):
        history.rebuild(scratch, mirror=True)
    assert not list(scratch.iterdir())


def test_anonymous_file_changes_detected(cohort):
    scratch, _, _ = cohort
    (previous.DATA / f"{previous.DAYS[0]}.csv").write_text("bad", encoding="utf-8")
    with pytest.raises(ValueError, match="panel changed"):
        history.rebuild(scratch, mirror=True)
    assert not list(scratch.iterdir())
