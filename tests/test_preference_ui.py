"""Exercise the static daily preference report exclusively on synthetic totals."""
from itertools import product
import json

import pytest
from streamlit.testing.v1 import AppTest

from src.agent_rl.preference import metrics
from ui import preference_page as page


def _report():
    days = tuple(f"2000-01-{i:02}" for i in range(1, 12))
    tasks, profiles = ("slow", "sparse"), ("tight", "medium")
    seeds, tapes, policies = range(5), range(3), tuple(page.POLICIES)
    rows = []
    for day, task, profile, seed, tape, name in product(days, tasks, profiles, seeds, tapes, policies):
        control = name == "imitation"
        positive = 0 if task == "sparse" and day == days[0] else 10
        quota = 1 if profile == "tight" else 3
        rows.append(dict(day=day, task=task, profile=profile, policy=name, seed=seed, tape=tape,
                         n=20, positive=positive, quota=quota, queries=quota, failures=int(tape == 0),
                         miss=2 + control if positive else 0, false_alarm=2 + 2 * control,
                         ticks=20 + 2 * control, loss=8 + control))
    return metrics.summarize(rows, days, tasks, profiles, seeds, tapes, policies, draws=100)


def _app():
    app = AppTest.from_string("from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
                              default_timeout=45)
    app.session_state["rl_environment"] = "全日等额偏好调度"
    app.run()
    assert not app.exception and not app.error
    return app


@pytest.fixture
def report(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    monkeypatch.setattr(page, "REPORT", path)
    return path


def test_matched_queries_intervals_and_daily_breakdown(report):
    report.write_text(json.dumps(_report(), allow_nan=False), encoding="utf-8")
    app = _app()
    assert not app.warning
    options = app.radio[0].options
    assert options.index("全日等额偏好调度") == options.index("额度交换与时序预测") + 1
    assert [m.value for m in app.metric] == ["-10.00", "-20.00", "-1.000", "-0.05000"]
    assert any("11 / 11 天" in c.value and "15 / 15" in c.value for c in app.caption)
    assert any("95% 区间 [-10.00, -10.00]" in c.value for c in app.caption)
    assert any("查询配平" in m.value and "11 次" in m.value for m in app.markdown)
    panel, daily = (table.value for table in app.dataframe)
    assert len(panel) == 6 and len(daily) == 11
    assert list(panel["策略"][:2]) == [page.POLICIES[k] for k in ("preference", "imitation")]
    assert set(daily["各策略查询次数"]) == {1} and set(panel["每船查询"]) == {"0.0500"}

    app.selectbox[2].select(page.POLICIES["myopic"])
    app.run()
    assert not app.exception and not app.warning
    assert any("稳定性检验未通过" in m.value for m in app.markdown)
    assert app.dataframe[0].value["策略"][1] == page.POLICIES["myopic"]

    app.selectbox[0].select_index(1)
    app.selectbox[1].select_index(1)
    app.selectbox[2].select(page.POLICIES["imitation"])
    app.run()
    assert not app.exception and not app.warning
    assert any("10 / 11 天" in c.value for c in app.caption)
    assert app.dataframe[1].value["漏报率差（百分点）"][0] == "—"
    assert set(app.dataframe[1].value["各策略查询次数"]) == {3}


def test_missing_or_inconsistent_report_shows_message(report):
    app = _app()
    assert "report.json" in app.warning[0].value and not app.metric
    report.write_text("{", encoding="utf-8")
    app.run()
    assert app.warning and not app.exception
    data = _report()
    data["panels"][0]["daily"][0]["summary"]["value"]["queries"] = .3
    report.write_text(json.dumps(data), encoding="utf-8")
    app.run()
    assert app.warning and not app.metric and not app.exception

    data = _report()
    pair = data["panels"][0]["paired"]["imitation"]
    pair["stable"] = False
    report.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="stability"):
        page._load()
