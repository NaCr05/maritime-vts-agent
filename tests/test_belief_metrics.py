"""Paired actual alarms, worst-day recall and post-hoc ROC checks."""
from itertools import product

import numpy as np
import pytest

from src.agent_rl.belief import metrics as m

DAYS = ("one", "two")
TRIALS = (11, 23)
TAPES = (701, 703)


def sample(policy, profile="tight", w=1):
    quota = 180 * w // m.PROFILES[profile]
    saved = int(policy == "rl")
    return dict(n=100*w, positive=10*w, full_n=180*w, full_positive=40*w, quota=quota,
                queries=quota, miss=w, full_miss=4*w, false_alarm=(38-saved)*w,
                full_false_alarm=(58-saved)*w, ticks=(12-2*saved)*w, full_ticks=(21-3*saved)*w,
                roc_tp=9*w, roc_fp=(45-2*saved)*w, roc_bg_tp=27*w, roc_bg_fp=25*w)


def schedules():
    for mode, t, p, d, s, h, a in product(m.MODES, m.TASKS, m.PROFILES, DAYS, TRIALS, TAPES, m.POLICIES):
        weight = (1+DAYS.index(d)) * (1+int(mode == "rush"))
        yield dict(mode=mode, task=t, profile=p, day=d, seed=s, tape=h, policy=a,
                   **sample(a, p, weight))


def summarize(rows):
    return m.summarize(rows, DAYS, TRIALS, TAPES, draws=100)


def arms():
    def make(a):
        return np.array([[m.fraction(sample(a, w=w))]*2 for w in (1, 2)])
    return make("rl"), make("adaptive")


def test_supports_operating_recall_and_stress_separation():
    rows = list(schedules())
    result = summarize(rows)
    assert result == summarize(rows[::-1])
    assert len(result["panels"]) == 8 and result["target"] == .9
    for p in result["panels"]:
        assert p["n"] == (300 if p["mode"] == "day" else 600)
        assert p["groups"] == 8
        assert p["quota"] == p["full_n"] // m.PROFILES[p["profile"]]
        assert tuple((r["candidate"], r["control"]) for r in p["comparisons"]) == m.PAIRS
        recall = p["recall"]["rl"]
        for group in recall.values():
            assert group["stable"] and group["minimum_day"] == group["minimum_trial"] == .9
            assert group["ci95"] == [.9, .9] and group["groups_ok"] == 8
        r = p["comparisons"][0]
        assert r["stable"] and r["stable_actual"] and r["stable_joint"]
        assert r["actual_groups"] == r["joint_groups"] == 8
        assert r["delta"]["fixed_fpr"] == pytest.approx(-1/90)
        assert r["delta"]["fpr"] == pytest.approx(-2/90)
        assert r["delta"]["fixed_bg_fpr"] == 0
        assert r["delta"]["delay_seconds"] == -12 and r["delta"]["bg_delay_seconds"] == -7.5


def test_roc_is_an_additional_veto_only():
    candidate, ref = arms()
    candidate[:, :, 0, m.FIELDS.index("bg_fnr")] += 1
    pair = m.paired(candidate, ref, draws=100)
    assert pair["stable_actual"] and not pair["stable_joint"] and not pair["stable"]
    assert pair["actual_groups"] == 4 and pair["joint_groups"] == 0
    assert pair["stable_background"] and not pair["stable_matched"]


@pytest.mark.parametrize("field", ["fixed_fnr", "fixed_bg_fnr"])
def test_pooled_recall_cannot_hide_a_day_below_target(field):
    candidate, ref = arms()
    i = m.FIELDS.index(field)
    # Both arms have identical recall and pass the pooled floor exactly.
    for arm in (candidate, ref):
        arm[0, :, 0, i] += 1
        arm[1, :, 0, i] -= 1
    report = m.paired(candidate, ref, draws=1000)
    recall = m._recall(candidate, m.prior.bootstrap(2, 1000))
    group = recall["new" if field == "fixed_fnr" else "background"]
    assert group["pooled"] == group["minimum_trial"] == .90
    assert group["minimum_day"] == group["ci95"][0] < .90
    assert group["days_ok"] == 1 and group["groups_ok"] == 2 and not group["stable"]
    assert report["stable_fnr"] and report["stable_background"]
    assert report["day_wins"]["actual"] == 1 and not report["stable_actual"]


def test_utc_day_resampling_keeps_trials_and_weights_together():
    candidate, ref = arms()
    i = m.FIELDS.index("fixed_fpr")
    candidate[:, :, 0, i] = ref[:, :, 0, i] + [[9, -1], [-1, -7]]
    report = m.paired(candidate, ref, draws=1000)
    assert report["delta"]["fixed_fpr"] == 0
    assert report["ci95"]["fixed_fpr"] == pytest.approx([-4/180, 4/90])
    assert not report["stable_actual"] and report["day_wins"]["actual"] == 1


def test_poor_trial_is_visible_even_if_every_day_passes():
    candidate, ref = arms()
    i = m.FIELDS.index("fixed_fpr")
    candidate[:, 0, 0, i] = ref[:, 0, 0, i]
    report = m.paired(candidate, ref, draws=100)
    assert report["day_wins"]["actual"] == 2
    assert report["trial_wins"]["actual"] == 1 and not report["stable_actual"]


@pytest.mark.parametrize("bad", ["missing", "duplicate", "mode", "budget", "roc", "population",
                                  "quota", "nan", "stopping", "shift"])
def test_invalid_schedules(bad):
    rows = list(schedules())
    if bad == "missing":
        rows.pop()
    elif bad == "duplicate":
        rows[0] = rows[1]
    elif bad == "mode":
        rows[0]["mode"] = "invalid"
    elif bad == "budget":
        rows[0]["queries"] += 1
    elif bad == "roc":
        rows[0]["roc_tp"] += 1
    elif bad == "population":
        rows[0]["full_positive"] += 1
    elif bad == "quota":
        for r in rows:
            r["quota"] = r["queries"] = 1
    elif bad == "nan":
        rows[0]["false_alarm"] = np.nan
    elif bad == "stopping":
        rows[0]["ticks"] += 1
    elif bad == "shift":
        for r in rows:
            if r["mode"] == "day" and r["profile"] == "tight":
                r["full_positive"] += 1
    with pytest.raises(ValueError):
        summarize(rows)


def test_incomplete_or_unfunded_comparison():
    candidate, ref = arms()
    with pytest.raises(ValueError):
        m.paired(candidate, ref[0])
    with pytest.raises(ValueError):
        m.paired(candidate[0], ref)
    candidate[:, :, 0, -1] += 1
    with pytest.raises(ValueError):
        m.paired(candidate, ref)


@pytest.mark.parametrize("policy", ["legacy", "erm", "dro", "adaptive"])
def test_supervised_stops_are_paired_by_failure_tape(policy):
    rows = list(schedules())
    for row in rows:
        if row["tape"] == TAPES[1]:
            row["ticks"] += 1
            row["full_ticks"] += 2
    assert len(summarize(rows)["panels"]) == 8
    changed = next(r for r in rows if r["tape"] == TAPES[1] and r["seed"] == TRIALS[1]
                   and r["policy"] == policy)
    changed["ticks"] -= 1
    with pytest.raises(ValueError, match="supervised stopping"):
        summarize(rows)
