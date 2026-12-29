"""Causal early stops and equal-spend replay on synthetic vessel streams."""
from dataclasses import replace

import pytest

from src.agent_rl.concurrent.data import Record
from src.agent_rl.deadline.policy import Choice
from src.agent_rl.listwise import stopping
from src.agent_rl.preference import desk
from src.agent_rl.stream.env import DEADLINE


def _worker(signals, paid, stop_at=3):
    tick = len(signals) - 1
    assert all(when <= tick for when, _ in paid)
    legal = len(paid) < 2 and (not paid or paid[-1][0] != tick)
    stop = "A" if tick >= stop_at else "C"
    return Choice("W" if tick < stop_at else stop, stop, 100.,
                  50. if legal else None, .05 if legal else None)


def _defer(s):
    return desk.DEFER if desk.DEFER in s.actions else s.actions[-1]


def _records(n, positive=False):
    minutes = "3" * 60 + "0" * 20 if positive else "2" * 80
    return [Record(f"{positive}-{i}", "N28W092", 7, minutes) for i in range(n)]


def test_pairs_use_prefix_keys_even_when_the_last_query_is_paid_later(monkeypatch):
    # Holding the only credit until tick 3 ensures its reply is unavailable
    # in both training states. The hidden outcome affects the label alone.
    monkeypatch.setattr(stopping.learning, "behavior",
                        lambda q, coin: desk.DEFER if desk.DEFER in q.actions else q.actions[0])
    monkeypatch.setattr("src.agent_rl.concurrent.env.failure", lambda *args: False)
    row = _records(1)[0]
    changed = replace(row, minutes=row.minutes[:60] + "0" * 20)
    negative, positive = [list(stopping.pairs([r], "slow", "tight", _worker, 7, 0))
                          for r in (row, changed)]
    expected = [(2, (2, 2), "C", -1), (3, (2, 2, 2), "C", -1)]
    assert [k for k, _ in negative] == [k for k, _ in positive] == expected
    # Stopping early prevents a false alarm or incurs a miss. Include the
    # saved wait and positive delay, without charging the moved query fee.
    assert [v for _, v in negative] == pytest.approx([1.08, 1.04])
    assert [v for _, v in positive] == pytest.approx([-3.84, -3.92])


def test_fit_learns_both_signs_and_abstains_for_rare_histories():
    n = stopping.SUPPORT + 5
    batch = _records(n) + _records(n, positive=True)
    scores, observations = stopping.fit([batch], "slow", "tight", _worker, 7)
    assert observations == 4 * n
    high = stopping.key((2, 2), (), _worker((2, 2), ()))
    low = stopping.key((3, 3), (), _worker((3, 3), ()))
    assert scores[high] > .4 and scores[low] < -1.
    gated = stopping.wrap(_worker, scores, 0.)
    assert gated((2, 2), ()).fallback == "C"
    assert gated((3, 3), ()).fallback == "W"
    assert gated((2, 3), ()).fallback == "W"
    sparse, count = stopping.fit([_records(stopping.SUPPORT - 1)], "slow", "tight", _worker, 7)
    assert not sparse and count == 2 * (stopping.SUPPORT - 1)


def test_gate_only_replaces_eligible_waits_strictly_above_cut():
    def worker(signals, paid):
        return _worker(signals, paid, DEADLINE)

    scores = {}
    for i in range(1, DEADLINE + 2):
        prefix = (3,) * i
        scores[stopping.key(prefix, (), worker(prefix, ()))] = .1
    active = stopping.wrap(worker, scores, .09)
    tie = stopping.wrap(worker, scores, .1)
    for i in range(1, DEADLINE + 2):
        prefix = (3,) * i
        base = worker(prefix, ())
        assert tie(prefix, ()) == base
        expected = replace(base, fallback=base.stop) if 2 <= i <= DEADLINE else base
        assert active(prefix, ()) == expected


@pytest.mark.parametrize("failed", [True, False])
def test_post_query_gate_distinguishes_failure_from_success_and_absence(monkeypatch, failed):
    monkeypatch.setattr("src.agent_rl.concurrent.env.failure", lambda *args: failed)
    signals = (2, 2)
    replies = [(), ((1, 0),), ((1, 3),), ((1, 37),)]
    keys = [stopping.key(signals, paid, _worker(signals, paid)) for paid in replies]
    assert [k[-1] for k in keys] == [-1, 0, 1, 2]
    # Before buying, exercise the stop fallback. A successful reply returns
    # the decision to the underlying worker, while a failed one still stops.
    gate = stopping.wrap(_worker, {keys[0]: .5, keys[1]: .4}, 0.)
    rows, meta = stopping.replay(_records(1), "tight", "slow", 29, _worker, _defer, gate)
    row, = rows
    assert row["queries"] == meta["quota"] == 1
    assert row["first_query"] == 1 and row["failures"] == int(failed)
    assert row["path"] == ("WQC" if failed else "WQWWA")
    assert row["tick"] == (1 if failed else 3)
    assert meta["exits"] == int(failed)


def test_unrevealed_reports_and_future_arrivals_do_not_change_an_early_stop():
    row = _records(1)[0]
    changed = replace(row, minutes=row.minutes[:20] + "0" * 60)
    late = replace(row, arrival=137, case_id="later")
    gate = stopping.wrap(_worker, {(2, (2, 2), "C", e): 1. for e in (-1, 0, 1, 2)}, 0.)
    results = []
    for group in ([row], [changed, late]):
        rows, _ = stopping.replay(group, "tight", "slow", 29, _worker, lambda s: 0, gate)
        results.append(rows[0])
    first, second = results
    assert not first["target"] and second["target"]
    assert first["path"] == second["path"]
    assert first["tick"] == second["tick"] == 1


def _check_wait_prefixes(rows, task):
    for now in range(desk.START, desk.LAST + 1):
        arrivals = [r for r in rows if r["arrival"] <= now]
        used = sum(min(r["tick"], now - r["arrival"] + 1) for r in arrivals)
        assert 10 * used <= len(arrivals) * desk.LIMITS[task][1]


@pytest.mark.parametrize("profile", desk.PROFILES)
@pytest.mark.parametrize("task", ["slow", "sparse"])
@pytest.mark.parametrize("failed", [False, True])
def test_replay_matches_ungated_desk_and_preserves_live_budgets(monkeypatch, profile, task, failed):
    monkeypatch.setattr("src.agent_rl.concurrent.env.failure", lambda *args: failed)

    def worker(signals, paid):
        return _worker(signals, paid, DEADLINE)

    group = [Record(f"{t}-{j}", "N28W092" if j else "N40W076", t, "2" * 80)
             for t in (*range(7, 21), 62, 63, 137) for j in range(4)]
    expected, trace, quota = desk.replay(group, profile, task, 29, worker, _defer)
    base, counts = stopping.replay(group, profile, task, 29, worker, _defer)
    assert base == expected
    assert counts == dict(quota=quota, mandatory=sum(r[3] for r in trace), exits=0)
    assert stopping.replay(group, profile, task, 29, worker, _defer,
                           stopping.wrap(worker, {}, 0.)) == (base, counts)

    gate = stopping.wrap(worker, {(2, (2, 2), "C", e): 1. for e in (-1, 0, 1, 2)}, .06)
    early, meta = stopping.replay(group, profile, task, 29, worker, _defer, gate)
    assert meta["exits"] == len(group) and meta["quota"] == quota > 0
    assert all(r["tick"] == 1 for r in early)
    assert sum(r["tick"] for r in early) < sum(r["tick"] for r in base)
    for rows in (base, early):
        _check_wait_prefixes(rows, task)
        assert sum(r["queries"] for r in rows) == quota
        assert sum(r["failures"] for r in rows) == (quota if failed else 0)
        assert all(r["queries"] <= 2 and r["path"].count("Q") == r["queries"] for r in rows)
