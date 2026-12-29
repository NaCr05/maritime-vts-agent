"""Exercise only synthetic listwise reports through the experiment selector."""
from itertools import product
import json

import pytest
from streamlit.testing.v1 import AppTest

from src.agent_rl.listwise import metrics
from ui import listwise_page as page


def _report():
    days = tuple(f"2000-01-{i:02}" for i in range(1, 7))
    tasks, profiles = ("slow", "sparse"), ("tight", "medium")
    seeds, tapes, names = range(5), range(3), tuple(page.POLICIES)
    rows = []
    for day, task, profile, seed, tape, name in product(days, tasks, profiles, seeds, tapes, names):
        full = name == "listwise_stop"
        delay = 0 if full or name == "listwise" else 2
        positive = 0 if task == "sparse" and day == days[0] else 10
        quota = 2 if profile == "tight" else 4
        rows.append(dict(day=day, task=task, profile=profile, policy=name, seed=seed, tape=tape,
                         n=20, positive=positive, quota=quota, queries=quota, failures=int(tape == 0),
                         miss=(1 if full else 2) if positive else 0, false_alarm=1 if full else 3,
                         ticks=20 + delay, loss=8 if full else 9, mandatory=1, exits=4 if full else 0))
    return metrics.summarize(rows, days, tasks, profiles, seeds, tapes, names, draws=100)


def _app():
    app = AppTest.from_string("from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
                              default_timeout=45)
    app.session_state["rl_environment"] = "列表排序与提前终止"
    app.run()
    assert not app.exception and not app.error
    return app


@pytest.fixture
def report(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    monkeypatch.setattr(page, "REPORT", path)
    return path


def test_six_day_differences_quota_and_learned_stops(report):
    report.write_text(json.dumps(_report(), allow_nan=False), encoding="utf-8")
    app = _app()
    assert not app.warning
    options = app.radio[0].options
    assert options.index("全日等额偏好调度") < options.index("列表排序与提前终止")
    assert [m.value for m in app.metric] == ["-10.00", "-20.00", "-1.000", "-0.05000"]
    assert any("6 / 6 天" in c.value and "15 / 15" in c.value for c in app.caption)
    assert any("查询配平" in m.value and "12 次" in m.value for m in app.markdown)
    summary, controls, daily = [table.value for table in app.dataframe]
    assert len(summary) == 7 and len(controls) == 6 and len(daily) == 6
    assert list(summary["策略"][:2]) == [page.POLICIES[k] for k in ("listwise_stop", "rank_sl_stop")]
    assert set(summary["主动查询比例"]) == {"50.00%"}
    assert summary["提前终止率"][0] == "20.00%"
    assert set(controls["对照策略"]) == set(page.POLICIES.values()) - {page.POLICIES[page.FOCAL]}
    assert list(controls["稳定通过"]) == ["是", "是", "是", "否", "是", "是"]
    assert set(daily["各策略查询次数"]) == {2}

    app.selectbox[2].select(page.POLICIES["listwise"])
    app.run()
    assert not app.warning and not app.exception
    assert any("稳定性检验未通过" in m.value for m in app.markdown)
    assert app.metric[2].value == "+0.000"

    app.selectbox[0].select_index(1)
    app.selectbox[1].select_index(1)
    app.selectbox[2].select(page.POLICIES["rank_sl"])
    app.run()
    assert not app.warning and not app.exception
    assert any("5 / 6 天" in c.value for c in app.caption)
    assert set(app.dataframe[0].value["主动查询比例"]) == {"75.00%"}
    assert app.dataframe[2].value["漏报率差（百分点）"][0] == "—"


def test_missing_report_or_invalid_strict_gate(report):
    app = _app()
    assert "docs/listwise/report.json" in app.warning[0].value and not app.metric
    data = _report()
    data["panels"][0]["paired"]["listwise"]["stable"] = True
    report.write_text(json.dumps(data), encoding="utf-8")
    app.run()
    assert app.warning and not app.exception and not app.metric
    data = _report()
    data["panels"][0]["summary"]["greedy"]["active_share"] = 1.01
    report.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="active_share"):
        page._load()
