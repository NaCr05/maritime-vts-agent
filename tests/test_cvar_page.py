"""Use synthetic replay rows only, including the real summary writer."""
from itertools import product

import pytest
from streamlit.testing.v1 import AppTest

from src.agent_rl.cvar import metrics
from ui import cvar_page as page


def _rows():
    for day, profile, policy, seed, tape, ship in product(
            page.DAYS, ("tight", "open"), metrics.POLICIES, range(5), range(3), range(4)):
        target = ship % 2 == 0
        worse = profile == "tight" and policy == "world_crl"
        # On day 2, one matched run ties. On day 3, all delay differences are zero.
        if day == page.DAYS[1] and seed == tape == 0:
            worse = False
        tick = 2 if worse and day != page.DAYS[2] else 1
        alert = target and not worse
        loss = tick * (0.06 if target else 0.02) + 4 * int(target and not alert)
        yield dict(day=day, task="slow", profile=profile, policy=policy, seed=seed, tape=tape,
                   zone=str(ship // 2), vessel=f"{day}-{ship}", arrival=8, target=target,
                   alert=alert, tick=tick, queries=0, failures=0, loss=loss, peak=2,
                   denied=0, first_query=-1, path="W" * tick + ("A" if alert else "C"))


def _app():
    app = AppTest.from_string("from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
                              default_timeout=45)
    app.session_state["rl_environment"] = "任务收益与 CVaR"
    app.run()
    assert not app.exception and not app.error
    return app


def test_real_summary_format_five_days_and_open_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(page, "REPORTS", tmp_path)
    metrics.report(_rows(), tmp_path, draws=20)
    app = _app()
    assert not app.warning
    assert [m.value for m in app.metric] == ["+2.0400", "+100.00", "+10.00", "+4.0600"]
    assert len(app.dataframe[0].value) == 9
    assert list(app.dataframe[1].value["通过"]) == ["是", "否", "否", "是", "是"]
    assert list(app.dataframe[1].value["联合获胜"])[:3] == ["15 / 15", "14 / 15", "0 / 15"]
    assert any("漏报保护始终以跨船残差 RL" in c.value for c in app.caption)
    app.selectbox[2].select_index(2)
    app.selectbox[3].select_index(0)
    app.run()
    assert not app.exception and not app.warning
    assert "不限额" in app.info[0].value
    assert len(app.dataframe) == 1 and "五项达标轮数" not in app.dataframe[0].value
    assert app.dataframe[0].value["策略"][1] == page.POLICIES["risk_sl"]


def test_absent_or_damaged_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(page, "REPORTS", tmp_path)
    app = _app()
    assert app.warning and not app.metric
    metrics.report(_rows(), tmp_path, draws=10)
    original = page._rows

    def damaged(name, *keys):
        rows = original(name, *keys)
        if name == "summary":
            rows[page.FOCAL]["safe_runs"] = "14"
        return rows

    monkeypatch.setattr(page, "_rows", damaged)
    app.run()
    assert app.warning and not app.exception and not app.metric


def test_no_pass_for_zero_delay_lower_bound_or_incomplete_runs(monkeypatch):
    def compare(day, *_):
        n = 14 if day == page.DAYS[1] else 15
        pair = dict(loss_lo=.01, fnr_lo=.02, delay_lo=0 if day == page.DAYS[0] else .1,
                    delta_loss=.03, delta_fnr=.04, delta_delay_minutes=.6, runs=n, joint_wins=n)
        return [], dict(safe_runs=n), pair

    monkeypatch.setattr(page, "_comparison", compare)
    rows = page._across_days("slow", "tight", "no_guard")
    assert [row["通过"] for row in rows] == ["否", "否", "是", "是", "是"]


def test_impossible_cvar_or_guard_record():
    row = dict(query_cost=.003, queries=.1, loss=.4, cvar=.39, fnr=.1, fpr=.12, delay_minutes=20,
               feasible="1", feasible_runs="12", guard="1", guard_runs="10", safe="1", safe_runs="11")
    with pytest.raises(ValueError, match="tail loss"):
        page._entry("myopic", row, 15, True)
    with pytest.raises(ValueError, match="joint constraints"):
        page._entry("myopic", dict(row, cvar=1), 15, True)
