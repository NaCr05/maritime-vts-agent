"""Render the new deadline comparison from synthetic trajectories only."""
from itertools import product

import pytest
from streamlit.testing.v1 import AppTest

from src.agent_rl.deadline import metrics
from ui import deadline_page as page


def _rows():
    for day, profile, policy, seed, tape, ship in product(
            page.DAYS, ("tight", "open"), metrics.POLICIES, range(5), range(3), range(4)):
        target = ship % 2 == 0
        # The first date has strictly cheaper decisions and equal recall.
        # Date 2 contains one tied run. Dates 3 and 4 tie one of the resources.
        more = profile == "tight" and policy == "task_cvar"
        if day == page.DAYS[1] and seed == tape == 0:
            more = False
        tick = 2 if more and day != page.DAYS[2] else 1
        calls = int(more and day != page.DAYS[3] and target)
        loss = tick * (0.06 if target else 0.02) + 0.03 * calls
        yield dict(day=day, task="slow", profile=profile, policy=policy, seed=seed, tape=tape,
                   zone=str(ship // 2), vessel=f"{day}-{ship}", arrival=8, target=target,
                   alert=target, tick=tick, queries=calls, failures=0, loss=loss, peak=2,
                   denied=0, first_query=0 if calls else -1,
                   path="Q" * calls + "W" * tick + ("A" if target else "C"))


def _app():
    app = AppTest.from_string("from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
                              default_timeout=45)
    app.session_state["rl_environment"] = "截止时间与两阶段查询"
    app.run()
    assert not app.exception and not app.error
    return app


def test_five_days_and_open_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(page, "REPORTS", tmp_path)
    metrics.report(_rows(), tmp_path, draws=20)
    app = _app()
    assert not app.warning
    assert [m.value for m in app.metric] == ["+0.0550", "+0.00", "+10.00", "+0.500"]
    assert list(app.dataframe[1].value["通过"]) == ["是", "否", "否", "否", "是"]
    assert list(app.dataframe[1].value["联合获胜"]) == ["15 / 15", "14 / 15", "0 / 15", "0 / 15", "15 / 15"]
    assert len(app.dataframe[0].value) == 9
    assert any("上轮任务收益策略" in c.value and "跨船残差 RL" in c.value for c in app.caption)
    app.selectbox[2].select_index(2)
    app.selectbox[3].select_index(0)
    app.run()
    assert not app.exception and not app.warning
    assert "不限额" in app.info[0].value
    assert len(app.dataframe) == 1 and "五项达标轮数" not in app.dataframe[0].value
    assert app.dataframe[0].value["策略"][1] == page.POLICIES["risk_sl"]


def test_zero_risk_lower_bounds_allowed_but_savings_strict(monkeypatch):
    def compare(day, *_):
        pair = dict(loss_lo=0., fnr_lo=0., query_lo=.4, delay_lo=1.,
                    delta_loss=.03, delta_fnr=.04, delta_delay_minutes=1.2, delta_queries=.5,
                    runs=15, joint_wins=15)
        i = page.DAYS.index(day)
        if i:
            pair[("loss_lo", "fnr_lo", "delay_lo", "query_lo")[i - 1]] = -.01 if i <= 2 else 0.
        return [], dict(safe_runs=15), pair

    monkeypatch.setattr(page, "_comparison", compare)
    rows = page._across_days("slow", "tight", "one_stage")
    assert [r["通过"] for r in rows] == ["是", "否", "否", "否", "否"]


def test_loss_and_recall_ties_do_not_cap_joint_wins(tmp_path, monkeypatch):
    monkeypatch.setattr(page, "REPORTS", tmp_path)
    def rows():
        # One false alarm costs exactly as much as the comparator's extra
        # 21 waits (10 positive) and 6 queries. Neither policy misses a positive.
        for policy, seed, tape, ship in product(metrics.POLICIES, range(5), range(3), range(10)):
            target = ship < 5
            baseline = policy == "task_cvar"
            tick = 3 + int(ship == 9) if baseline else 1
            calls = int(baseline and ship < 6)
            alert = target or (not baseline and ship == 9)
            loss = tick * (0.06 if target else 0.02) + 0.03 * calls + int(alert and not target)
            yield dict(day=page.DAYS[0], task="slow", profile="tight", policy=policy, seed=seed,
                       tape=tape, zone=str(ship), vessel=str(ship), arrival=8, target=target,
                       alert=alert, tick=tick, queries=calls, failures=0, loss=loss, peak=1,
                       denied=0, first_query=0 if calls else -1,
                       path="Q" * calls + "W" * tick + ("A" if alert else "C"))

    metrics.report(rows(), tmp_path, draws=20)
    _, _, pair = page._comparison(page.DAYS[0], "slow", "tight", "task_cvar")
    assert pair["ties"] == pair["joint_wins"] == "15" and pair["fnr_wins"] == "0"


def test_missing_and_inconsistent_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(page, "REPORTS", tmp_path)
    app = _app()
    assert app.warning and not app.metric
    metrics.report(_rows(), tmp_path, draws=10)
    original = page._rows

    def damaged(name, *keys):
        rows = original(name, *keys)
        if name == "paired":
            rows["task_cvar"]["query_wins"] = "14"
        return rows

    monkeypatch.setattr(page, "_rows", damaged)
    app.run()
    assert app.warning and not app.exception and not app.metric
    with pytest.raises(ValueError, match="joint wins"):
        page._comparison(page.DAYS[0], "slow", "tight", "task_cvar")
