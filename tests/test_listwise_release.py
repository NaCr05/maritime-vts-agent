"""Check the public six-day listwise study without retrieving or fitting data."""
from collections import defaultdict
import csv
from itertools import product

from docs.listwise import eligibility, verify
from src.agent_rl.listwise import benchmark as b, data, train
from src.agent_rl.preference import desk
from ui import listwise_page


def test_frozen_validation_choices_and_parameters():
    verify.verify_lock()
    assert (len(data.TRAIN), len(data.VALID), len(data.DAYS)) == (5, 2, 6)
    assert len(b.SEEDS) == 5 and len(b.TAPES) == 3
    assert len(train.POLICIES) == 7 and b.DRAWS == 10000


def test_archive_includes_only_new_dates_and_matching_reports():
    eligibility.check()
    records = verify.audit_days()
    assert set(records) == set(data.DAYS)
    assert {f.stem for f in data.DATA.glob("*.csv")} == set(data.SHA)
    assert verify.verify_runs(records) == (360, 2520)
    # Weighting settings equally and pooling all positives give opposite signs.
    matched = defaultdict(dict)
    for file in b.ROOT.glob("runs-*.csv"):
        with file.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                key = (file.name, r["day"], r["seed"], r["tape"])
                matched[key][r["policy"]] = tuple(int(r[k]) for k in
                                                  ("miss", "false_alarm", "ticks", "positive", "queries"))
    assert len(matched) == 360
    for policy, misses, false_alarms in (("listwise_stop", 3981, 15861), ("rank_sl_stop", 3973, 15892)):
        totals = [sum(v) for v in zip(*(g[policy] for g in matched.values()))]
        assert totals[:2] == [misses, false_alarms]
        assert totals[3:] == [14460, 11160]
    wins = sum(all(a < b for a, b in zip(g["listwise_stop"][:3], g["rank_sl_stop"][:3]))
               for g in matched.values())
    assert wins == 4


def test_dashboard_matches_all_paired_runs():
    panels, draws = listwise_page._load()
    assert draws == b.DRAWS
    assert set(panels) == set(product(b.TASKS, desk.PROFILES))
    assert sum(p["paired"]["rank_sl_stop"]["delta"]["fnr"] for p in panels.values()) < 0
    assert not any(c["stable"] for p in panels.values() for c in p["paired"].values())
    for panel in panels.values():
        assert panel["days"] == 6 and panel["runs"] == 15
        assert len(listwise_page._controls(panel)) == 6
        for baseline in panel["paired"]:
            assert len(listwise_page._scores(panel, baseline)) == 7
