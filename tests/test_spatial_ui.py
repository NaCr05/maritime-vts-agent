"""Offline checks for the paired action and background dashboard."""
from itertools import product
import json

import pytest
from streamlit.testing.v1 import AppTest

from src.agent_rl.spatial import metrics as m
from ui import spatial_page as page


def sample(*, unsupported=False):
    days = ("2025-03-01", "2025-04-01", "2025-04-02")
    rows = []
    for t, p, d, a in product(m.TASKS, m.PROFILES, days, m.POLICIES):
        y = 0 if unsupported and d == days[0] else 10
        missed = y // 10
        fp = 32 - int(a in ("rl", "query"))
        ticks = 10 - int(a in ("rl", "wait"))
        rows.append(dict(mode="day", task=t, profile=p, day=d, seed=11, tape=701, policy=a,
                         n=50, positive=y, full_n=120, full_positive=y+20,
                         quota=120//m.PROFILES[p], queries=120//m.PROFILES[p],
                         miss=missed, full_miss=missed+1, false_alarm=fp, full_false_alarm=fp+40,
                         ticks=ticks, full_ticks=ticks+10, roc_tp=9 if y else -1,
                         roc_fp=20 if y else -1, roc_bg_tp=18 if y else -1, roc_bg_fp=30 if y else -1))
    return m.summarize(rows, days, (11,), (701,), 20)


@pytest.fixture
def report(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    monkeypatch.setattr(page, "REPORT", path)
    return path


def screen():
    app = AppTest.from_string(
        "from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)", default_timeout=60)
    app.session_state["rl_environment"] = "时空建模与任务约束"
    app.run()
    assert not app.exception and not app.error
    return app


def test_query_wait_ablations_and_false_alarm_denominators(report):
    report.write_text(json.dumps(sample()), encoding="utf-8")
    app = screen()
    assert not app.warning
    assert [e.value for e in app.selectbox] == ["报告稀疏", "紧张", "联合学习 − 完整时空监督"]
    assert len(app.selectbox[-1].options) == len(m.PAIRS)
    assert any("只有一个测试日" in c.value for c in app.caption)
    assert [e.value for e in app.metric] == ["90.00%", "77.50%", "95.00%", "80.00%"]
    results, deltas, ablations, checks, dates = [e.value for e in app.dataframe]
    assert len(results) == len(m.POLICIES) and results["首见报警占比"][0] == "80.00%"
    assert deltas["差值"][0] == "-2.500" and deltas["差值"][1] == "-12.00"
    assert ablations["训练干预"][5] == "交互项" and ablations["首见误报率"][5] == "+0.000"
    assert checks["稳定性"][5] == "通过" and dates["实付查询"].sum() == 30
    for i in (0, 1, 2):
        app.selectbox[i].select_index(1)
    app.run()
    assert not app.warning and not app.exception
    assert app.selectbox[2].value == "联合学习 − 单步收益"
    assert app.dataframe[-1].value["实付查询"].sum() == 60


def test_empty_positive_day_is_visible(report):
    report.write_text(json.dumps(sample(unsupported=True)), encoding="utf-8")
    app = screen()
    assert not app.warning
    assert any("最低日召回 —" in c.value for c in app.caption)
    assert app.dataframe[-1].value["首见正例"][0] == 0
    checks = app.dataframe[-2].value
    assert checks["日期"][0] == "2 / 2" and checks["稳定性"][0] == "无法判断"


def test_invalid_or_missing_report(report):
    app = screen()
    assert not app.metric and "docs/spatial/report.json" in app.warning[0].value
    original = sample()
    for issue in ("quota", "pair", "support", "stability", "interaction"):
        study = json.loads(json.dumps(original))
        panel = study["panels"][0]
        if issue == "quota":
            panel["summary"]["rl"]["queries"] = 0.
        elif issue == "pair":
            panel["comparisons"][0]["delta"]["fixed_fpr"] = 0.
        elif issue == "support":
            panel["daily"][0]["positive"] += 1
        elif issue == "stability":
            panel["comparisons"][0]["stable_constrained"] = False
        else:
            panel["interaction"]["ci95"]["delay_seconds"] = [2., 0.]
        report.write_text(json.dumps(study), encoding="utf-8")
        with pytest.raises(ValueError):
            page._load()
    app = screen()
    assert app.warning and not app.metric
