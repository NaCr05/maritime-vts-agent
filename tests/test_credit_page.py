"""Render the credit dashboard from synthetic, matched trajectories only."""
from itertools import product

import pytest
from streamlit.testing.v1 import AppTest

from src.agent_rl.credit import data, metrics
from ui import credit_page as page


def _rows():
    for day, profile, policy, seed, tape, ship in product(
            data.DAYS, ("tight", "open"), metrics.POLICIES, range(5), range(3), range(4)):
        target = ship % 2 == 0
        # Equal resources throughout. Day 2 has one tied run, days 3/4 improve
        # only one error rate, day 5 improves both but in a single zone.
        error = profile == "tight" and policy == "deadline"
        if day == data.DAYS[1] and seed == tape == 0:
            error = False
        if (day == data.DAYS[2] and target) or (day == data.DAYS[3] and not target):
            error = False
        if day == data.DAYS[4] and ship >= 2:
            error = False
        alert = target != error
        yield dict(day=day, task="slow", profile=profile, policy=policy, seed=seed, tape=tape,
                   zone=str(ship // 2), vessel=f"{day}-{ship}", arrival=8, target=target,
                   alert=alert, tick=0, queries=0, failures=0, loss=(4 if target else 1) * error,
                   peak=2, denied=0, first_query=-1, path="A" if alert else "C")


def _app():
    app = AppTest.from_string("from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
                              default_timeout=45)
    app.session_state["rl_environment"] = "资源预测与多船信用分配"
    app.run()
    assert not app.error and not app.exception
    return app


def test_five_days_and_unlimited_guard(tmp_path, monkeypatch):
    assert page.DAYS == data.DAYS and tuple(page.POLICIES) == metrics.POLICIES
    monkeypatch.setattr(page, "REPORTS", tmp_path)
    metrics.report(_rows(), tmp_path, draws=100)
    app = _app()
    assert not app.warning
    assert [m.value for m in app.metric] == ["+2.5000", "+100.00", "+100.00", "+0.00", "+0.000"]
    results, dates = [table.value for table in app.dataframe]
    assert len(results) == 9 and results["策略"][1] == page.POLICIES["deadline"]
    assert list(dates["联合获胜"]) == ["15 / 15", "14 / 15", "0 / 15", "0 / 15", "15 / 15"]
    assert list(dates["区间达标"]) == ["是", "是", "否", "否", "否"]
    assert list(dates["通过"]) == ["是", "否", "否", "否", "否"]
    app.selectbox[2].select_index(2)
    app.selectbox[3].select_index(0)
    app.run()
    assert not app.exception and not app.warning
    assert "风险监督" in app.info[0].value
    assert len(app.dataframe) == 1 and "五项达标轮数" not in app.dataframe[0].value
    assert app.dataframe[0].value["策略"][1] == page.POLICIES["risk_sl"]


@pytest.mark.parametrize("violation", [None, "loss", "delay", "query", "fnr", "fpr", "runs"])
def test_interval_thresholds_allow_only_cost_ties(monkeypatch, violation):
    def compare(day, *_):
        pair = dict(loss_lo=0., fnr_lo=.1, fpr_lo=.2, query_lo=0., delay_lo=0.,
                    delta_loss=.03, delta_fnr=.2, delta_fpr=.3, delta_delay_minutes=1., delta_queries=.2,
                    runs=15, joint_wins=15)
        if violation == "runs":
            pair.update(runs=14, joint_wins=14)
        elif violation:
            pair[violation + "_lo"] = 0. if violation in ("fnr", "fpr") else -.01
        return [], dict(safe_runs=pair["runs"]), pair

    monkeypatch.setattr(page, "_comparison", compare)
    rows = page._across_days("slow", "tight", "local_credit")
    assert all(row["通过"] == ("否" if violation else "是") for row in rows)


def test_missing_and_inconsistent_comparison(tmp_path, monkeypatch):
    monkeypatch.setattr(page, "REPORTS", tmp_path)
    app = _app()
    assert app.warning and not app.metric
    metrics.report(_rows(), tmp_path, draws=10)
    original = page._rows

    def damaged(name, *keys):
        rows = original(name, *keys)
        if name == "paired":
            rows["deadline"]["fpr_wins"] = "14"
        return rows

    monkeypatch.setattr(page, "_rows", damaged)
    app.run()
    assert app.warning and not app.exception and not app.metric
    with pytest.raises(ValueError, match="joint wins"):
        page._comparison(page.DAYS[0], "slow", "tight", "deadline")
