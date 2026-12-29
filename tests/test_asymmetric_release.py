"""Check the public paired evidence without fitting models or contacting NOAA."""
from itertools import product

from docs.asymmetric import verify
from src.agent_rl.asymmetric import benchmark as b, data, forward, replay, train
from src.agent_rl.exchange import source
from ui import asymmetric_page


def test_archived_risk_grid_and_unseen_dates():
    verify.verify_fit()
    assert len(data.DAYS) == 6 and len(forward.DAYS) == 3
    assert not (set(source.PINS) | set(source.REJECTED)) & set(forward.DAYS)
    assert set(b.STUDIES) == {"retrospective", "forward"}
    assert {f.stem for f in data.DATA.glob("*.csv")} == set(data.DAYS) | set(forward.DAYS)
    assert len(b.SEEDS) == 5 and len(b.TAPES) == 3
    assert len(train.POLICIES) == 8 and b.DRAWS == 10000


def test_each_matched_policy_preserves_its_own_elective_prefix():
    assert verify.verify_runs(verify.panels()) == (540, 12960)


def test_dashboard_includes_all_modes_and_comparators():
    results = asymmetric_page._load()
    assert set(results) == set(b.STUDIES)
    for study, items in results.items():
        assert set(items) == set(replay.TRACKS)
        for mode, (panels, draws) in items.items():
            assert set(panels) == set(product(b.TASKS, b.desk.PROFILES))
            assert draws == b.DRAWS
            for p in panels.values():
                assert p["groups"] == 15 * len(b.STUDIES[study])
                if mode == "matched":
                    assert p["groups"] == p["matched_groups"]
                assert len(asymmetric_page._controls(p)) == 7
                for name in p["paired"]:
                    scores, risks = asymmetric_page._scores(p, name)
                    assert len(scores) == len(risks) == 8


def test_two_unpaced_arms_keep_their_own_prefix_at_the_smaller_count():
    from docs.asymmetric import sensitivity

    assert sensitivity.check() == 540
