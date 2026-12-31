"""Require the independent CSV audit to catch unsupported numerical claims."""
from copy import deepcopy
from itertools import product

import pytest

from docs.event.independent import check
from src.agent_rl.event import metrics as m

DAYS = ("2025-01-01", "2025-01-02", "2025-02-17")
SEEDS, TAPES = (11, 13), (1, 2)


def fixture(empty=False):
    rows = []
    for task, profile, d, a, s, h in product(m.TASKS, m.PROFILES, DAYS, m.POLICIES, SEEDS, TAPES):
        i = DAYS.index(d) + 1
        y = 0 if empty and i == 1 else i*10
        miss = y // 10
        fp = i*32 - (h + (s == 13) if a == "rl" and i < 3 else 0)
        wait = i*10 - int(a == "rl") * (h + (profile == "tight"))
        total = wait + i*30 + int(a == "rl" and i == 1)
        quota = i*120 // m.PROFILES[profile]
        rows.append(dict(mode="day", task=task, profile=profile, day=d, seed=s, tape=h, policy=a,
                         n=50*i, positive=y, full_n=120*i, full_positive=y+20*i, quota=quota, queries=quota,
                         miss=miss, full_miss=miss+i, false_alarm=fp, full_false_alarm=fp+40*i,
                         ticks=wait, full_ticks=total, roc_tp=.9*y if y else -1, roc_fp=20*i if y else -1,
                         roc_bg_tp=18*i if y else -1, roc_bg_fp=30*i if y else -1,
                         visits=120*i+total, hold1=total, hold2=0, hold3=0, slept=0, released=0, interrupts=0,
                         cut_updates=0, infeasible_flags=0, cut_sum=i*120*81000))
    return rows, m.summarize(rows, DAYS, SEEDS, TAPES, 100)


@pytest.mark.parametrize("empty", [True, False])
def test_verifies_independently_without_analysis_functions(monkeypatch, empty):
    rows, report = fixture(empty)

    def blocked(*args, **kwargs):
        pytest.fail("CSV audit called the main statistics implementation")

    for name in ("summarize", "fraction", "bootstrap", "_panel", "_compare"):
        monkeypatch.setattr(m, name, blocked)
    check(reversed(rows), report, DAYS)


def test_rejects_incorrect_support_bootstrap_and_verdict():
    rows, original = fixture()
    for mutation in ("payments", "background", "bootstrap", "dates", "recall", "stability", "monthly"):
        report = deepcopy(original)
        panel = report["panels"][0]
        primary = panel["comparisons"][0]
        if mutation == "payments":
            modified = [dict(r, queries=r["queries"]+1) if r["policy"] == "voi" else r for r in rows]
            with pytest.raises(AssertionError):
                check(modified, report, DAYS)
            continue
        if mutation == "background":
            panel["summary"]["rl"]["fixed_bg_fpr"] -= .01
        elif mutation == "bootstrap":
            report["breakdown"]["by_task"]["sparse"]["contrasts"][0]["ci95"]["delay_seconds"][0] += 1.
        elif mutation == "dates":
            primary["day_wins"]["fpr"] += 1
        elif mutation == "recall":
            panel["recall"]["voi"]["background"]["ci95"][1] -= .01
        elif mutation == "stability":
            primary["stable_constrained"] = not primary["stable_constrained"]
        else:
            primary["monthly"]["2025-01"]["valid"]["actual"] -= 1
        with pytest.raises(AssertionError):
            check(rows, report, DAYS)
