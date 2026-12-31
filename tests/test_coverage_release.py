"""Release checks for actual admission, calibration, action masks and matching."""
from itertools import product

from docs.coverage import verify
from docs.preference.verify import compare
from src.agent_rl.coverage import benchmark as b, control, data, metrics as m
from ui import coverage_page


def test_new_roster_and_unchanged_dates():
    dev = data.manifest("dev")
    blind = data.manifest("blind")
    assert blind["distinct_ids"] - dev["distinct_ids"] == sum(
        v["scored"] for v in blind["panels"].values())
    for stage,days in (("dev",data.DEV), ("blind",data.DAYS)):
        path = data.DATA/stage
        assert {p.stem for p in path.glob("*.csv")} == set(days)
        assert {p.stem for p in (path/"context").glob("*.csv")} == set(days)
    assert dev["distinct_ids"] >= data.history.manifest("dev")["distinct_ids"]


def test_policy_updates_and_head_masks():
    _,rules,_,actors,*_ = b.check_lock()
    assert len(actors) == 60
    for t,p in product(m.TASKS,m.PROFILES):
        stored = b._read(b.ROOT/f"policy-{t}-{p}.json")["policies"]
        for seed in b.SEEDS:
            q,w,j = (actors[t,p,a,seed] for a in control.ARMS)
            assert not q[1].any() and not w[0].any()
            sets = [stored[f"{arm}-{seed}"]["steps"] for arm in control.ARMS]
            assert all(len(s) == 16 for s in sets)
            for steps in zip(*sets,strict=True):
                assert len({(v["date"],tuple(v["tape"]),tuple(v["ref"])) for v in steps}) == 1
        global_cut = rules[f"{t}-{p}"]["global"]
        for v in rules[f"{t}-{p}"].values():
            for g,x in v["support"].items():
                shared = global_cut["support"][g]
                assert all(x[k] == shared[k] for k in ("positives","negatives"))
            assert v["feasible"] == all(x["fnr"] <= .1+m.EPS and x["fpr"] <= m.FPR_CAP+m.EPS
                                        for x in v["support"].values())


def test_reproduce_counts_intervals_and_display():
    (full,n),groups,rows = verify.verify()
    assert (groups,rows) == (660,6600)
    panels,monthly,draws = coverage_page._load()
    assert len(panels) == 4 and draws == 10000
    for cell in panels.values():
        assert (cell["full_n"],cell["n"],cell["groups"]) == (full,n,165)
        assert cell["comparisons"][0]["control"] == "dual"
        assert cell["comparisons"][0]["candidate"] == "rl"


def test_actual_decisions_and_all_billed_actions_on_one_day():
    trained = b.check_lock()
    day,seed,tape = b.DAYS[0],b.SEEDS[0],b.TAPES[0]
    expected = {(r["task"],r["profile"],r["policy"]):r for r in verify.records()
                if (r["day"],r["seed"],r["tape"]) == (day,seed,tape)}
    audit = b.Audit()
    for r in b.evaluate(day,trained,[seed],[tape],audit):
        compare(expected.pop((r["task"],r["profile"],r["policy"])),r)
    assert audit.count == 32 and not expected
