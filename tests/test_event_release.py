"""Frozen inputs, independent recount and billing for all ten arms."""
from itertools import product

from docs.event import verify
from docs.preference.verify import compare
from src.agent_rl.event import benchmark as b, control, data, metrics as m
from ui import event_page


def test_new_roster_and_unchanged_dates():
    dev = data.source.manifest("dev")
    blind = data.manifest()
    days = data.days()
    assert blind["distinct_ids"] - dev["distinct_ids"] == sum(
        v["scored"] for v in blind["panels"].values())
    assert (set(days) | set(blind["rejected"])) == set(data.PLANNED)
    assert not set(days).intersection(data.source.PLANNED + data.source.DEV)
    assert {p.stem for p in data.DATA.glob("*.csv")} == set(days)
    assert {p.stem for p in (data.DATA/"context").glob("*.csv")} == set(days)


def test_policy_updates_and_head_masks():
    *_, actors = b.check_lock()
    assert len(actors) == 80
    for t,p in product(m.TASKS,m.PROFILES):
        stored = b._read(b.ROOT/f"policy-{t}-{p}.json")["policies"]
        for seed in b.SEEDS:
            fixed,q,w,j = (actors[t,p,a,seed] for a in control.ARMS)
            assert not fixed[2].any() and not q[1:].any() and not w[0].any()
            assert j.shape == (3,8)
            sets = [stored[f"{arm}-{seed}"]["steps"] for arm in control.ARMS]
            assert all(len(s) == 16 for s in sets)
            for steps in zip(*sets,strict=True):
                assert len({(v["date"],tuple(v["tape"])) for v in steps}) == 1
                assert len({tuple(v["ref"]) for v in steps[1:]}) == 1


def test_reproduce_counts_intervals_and_display():
    (full,n),groups,rows = verify.verify()
    assert (groups,rows) == (60*len(data.days()),600*len(data.days()))
    panels,monthly,activity,draws = event_page._load()
    assert len(panels) == 4 and draws == 10000 and activity
    for cell in panels.values():
        assert (cell["full_n"],cell["n"],cell["groups"]) == (full,n,15*len(data.days()))
        assert cell["comparisons"][0]["control"] == "voi"
        assert cell["comparisons"][0]["candidate"] == "rl"


def test_actual_decisions_and_all_billed_actions_on_one_day():
    trained = b.check_lock()
    day,seed,tape = data.days()[0],b.SEEDS[0],b.TAPES[0]
    expected = {(r["task"],r["profile"],r["policy"]):r for r in verify.records()
                if (r["day"],r["seed"],r["tape"]) == (day,seed,tape)}
    audit = b.prev.Audit()
    for r in b.evaluate(day,trained,[seed],[tape],audit):
        compare(expected.pop((r["task"],r["profile"],r["policy"])),r)
    assert audit.count == 40 and not expected
