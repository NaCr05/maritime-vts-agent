"""Exercise coverage and waiting comparisons on synthetic records only."""
from itertools import product
import json

import pytest
from streamlit.testing.v1 import AppTest

from src.agent_rl.coverage import data, metrics as m
from ui import coverage_page as page


def sample(days, *, empty=False):
    rows = []
    for t, p, d, a in product(m.TASKS, m.PROFILES, days, m.POLICIES):
        y = 0 if empty and d == days[0] else 10
        miss = y // 10
        fp = 32 - int(a in ("rl", "query"))
        ticks = 10 - int(a in ("rl", "wait"))
        quota = 120 // m.PROFILES[p]
        rows.append(dict(mode="day", task=t, profile=p, day=d, seed=11, tape=701, policy=a,
                         n=50, positive=y, full_n=120, full_positive=y+20, quota=quota, queries=quota,
                         miss=miss, full_miss=miss+1, false_alarm=fp, full_false_alarm=fp+40,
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
    app.session_state["rl_environment"] = "覆盖校准与安全调度"
    app.run()
    assert not app.exception and not app.error
    return app


def test_switch_task_budget_contrast_and_validation_sample(report):
    report.write_text(json.dumps(sample(data.DAYS)), encoding="utf-8")
    report.with_name("validation.json").write_text(json.dumps(sample(data.VALID, empty=True)), encoding="utf-8")
    app = screen()
    assert not app.warning
    assert len(app.selectbox[-1].options) == len(m.PAIRS)
    assert [e.value for e in app.metric] == ["90.00%", "77.50%", "95.00%", "80.00%"]
    scores, differences, effects, months, checks, dates = [e.value for e in app.dataframe]
    assert len(scores) == len(m.POLICIES) and scores["首见报警占比"][0] == "80.00%"
    assert differences["差值"][0] == "-2.500" and differences["差值"][1] == "-12.00"
    assert effects["干预"].iloc[-1] == "查询与等待交互项"
    assert effects["首见误报率"].iloc[-1] == "+0.000"
    assert months["月份"].tolist() == sorted({d[:7] for d in data.DAYS})
    assert checks["稳定性"].iloc[-1] == "通过" and dates["实付查询"].sum() == 10*len(data.DAYS)
    assert any("690 秒" in c.value for c in app.caption)

    app.checkbox(key="coverage_validation").check()
    app.selectbox(key="coverage_task").select_index(1)
    app.selectbox(key="coverage_profile").select_index(1)
    app.selectbox(key="coverage_pair").select_index(12)
    app.run()
    assert not app.exception and not app.warning
    assert app.selectbox[-1].value == "原联合加保护 − 原联合"
    assert app.dataframe[-1].value["实付查询"].sum() == 20*len(data.VALID)
    assert any("最低日召回 —" in c.value for c in app.caption)
    assert any("1,080 秒" in c.value for c in app.caption)
    assert app.dataframe[-2].value["稳定性"][0] == "无法判断"


def test_missing_or_invalid_report_does_not_fall_back(report):
    app = screen()
    assert not app.metric and "docs/coverage/report.json" in app.warning[0].value
    original = sample(data.DAYS)
    for issue in ("quota", "guard", "dates", "pair", "support", "months"):
        study = json.loads(json.dumps(original))
        panel = study["panels"][0]
        if issue == "quota":
            panel["summary"]["rl"]["queries"] = 0.
        elif issue == "guard":
            # Shift all means, preserving every contrast and violating the wait cap.
            for row in panel["summary"].values():
                row["delay_seconds"] += 1500.
                row["bg_delay_seconds"] += 1500.
        elif issue == "dates":
            panel["daily"][0]["day"] = data.VALID[0]
        elif issue == "pair":
            panel["comparisons"][0]["delta"]["fixed_fpr"] = 0.
        elif issue == "support":
            panel["daily"][0]["positive"] += 1
        else:
            study["breakdown"]["by_task"]["sparse"]["month"].popitem()
        report.write_text(json.dumps(study), encoding="utf-8")
        with pytest.raises(ValueError):
            page._load()
    app = screen()
    assert app.warning and not app.metric
