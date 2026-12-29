"""Recompute every public full-day quota, rate and paired confidence interval."""
from itertools import product

from docs.preference import verify
from src.agent_rl.preference import benchmark as b, data, desk, learning
from ui import preference_page


def test_locked_sources_and_weights():
    verify.verify_lock()
    assert len(data.TRAIN) == 5 and len(data.VALID) == 2 and len(data.DAYS) == 11
    assert len(b.SEEDS) == 5 and len(b.TAPES) == 3
    assert len(learning.POLICIES) == 6 and b.DRAWS == 10000


def test_historical_exclusions_and_causal_panels():
    records = verify.panels()
    assert set(records) == set(data.DAYS)
    for fleet in records.values():
        assert max(r.arrival for r in fleet) - min(r.arrival for r in fleet) >= 96
        assert len({r.zone for r in fleet}) > 1


def test_matched_actual_expenditure_and_paired_inference():
    assert verify.verify_results(verify.panels()) == 3960


def test_dashboard_loads_each_published_comparison():
    panels, draws = preference_page._load()
    assert draws == b.DRAWS
    assert set(panels) == set(product(b.TASKS, desk.PROFILES))
    for panel in panels.values():
        assert panel["days"] == 11 and panel["runs"] == 15
        assert len(panel["paired"]) == 5
        for baseline in panel["paired"]:
            assert len(preference_page._scores(panel, baseline)) == 6
            assert len(preference_page._daily(panel, baseline)) == 11
