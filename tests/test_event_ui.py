"""Exercise the event dashboard on wholly synthetic dates and decision counters."""
from itertools import product
import json

import pytest
from streamlit.testing.v1 import AppTest

from src.agent_rl.event import metrics as m
from ui import event_page as page

CALENDAR = {False: ("2020-01-01", "2020-02-01", "2020-03-01"), True: ("2019-11-01", "2019-11-02")}


def sample(validation=False):
    rows = []
    days = CALENDAR[validation]
    for t, p, d, a in product(m.TASKS, m.PROFILES, days, m.POLICIES):
        y = 0 if validation and d == days[0] else 10
        miss = y // 10
        fp = 32 - int(a in ("rl", "query"))
        ticks = 10 - int(a in ("rl", "wait"))
        quota = 120 // m.PROFILES[p]
        multi = int(a in ("static", "voi", "query", "wait", "rl"))
        rows.append(dict(mode="day", task=t, profile=p, day=d, seed=11, tape=701, policy=a,
                         n=50, positive=y, full_n=120, full_positive=y+20, quota=quota, queries=quota,
                         miss=miss, full_miss=miss+1, false_alarm=fp, full_false_alarm=fp+40,
                         ticks=ticks, full_ticks=ticks+10, roc_tp=9 if y else -1,
                         roc_fp=20 if y else -1, roc_bg_tp=18 if y else -1, roc_bg_fp=30 if y else -1,
                         visits=120+ticks+10-multi, hold1=ticks+10-2*multi, hold2=multi, hold3=0,
                         slept=multi, released=0, interrupts=0, cut_updates=0, infeasible_flags=0,
                         cut_sum=120*81000))
    return m.summarize(rows, days, (11,), (701,), 20)


@pytest.fixture
def report(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    monkeypatch.setattr(page, "REPORT", path)
    monkeypatch.setattr(page, "_days", CALENDAR.__getitem__)
    return path


def screen():
    app = AppTest.from_string(
        "from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)", default_timeout=60)
    app.session_state["rl_environment"] = "在线风险控制与事件调度"
    app.run()
    assert not app.exception and not app.error
    return app


def test_event_view_switches_dataset_pair_task_and_budget(report):
    report.write_text(json.dumps(sample()), encoding="utf-8")
    report.with_name("validation.json").write_text(json.dumps(sample(True)), encoding="utf-8")
    app = screen()
    assert not app.warning and len(app.selectbox[-1].options) == len(m.PAIRS)
    assert [e.value for e in app.metric] == ["90.00%", "77.50%", "95.00%", "80.00%"]
    scores, effects, months, checks, events, dates = [e.value for e in app.dataframe]
    assert len(scores) == len(m.POLICIES) and scores["首见报警占比"][0] == "80.00%"
    assert effects["差值"][0] == "-2.500" and effects["差值"][1] == "-12.00"
    assert len(months) == 3 and checks["稳定性"].iloc[-1] == "通过"
    assert dates["实付查询"].sum() == 30 and events["两步等待"].iloc[-1] == 12
    assert (events["平均终止阈值"] == "0.0810").all()
    app.checkbox(key="event_validation").check()
    for name in ("task", "profile", "pair"):
        app.selectbox(key="event_"+name).select_index(1)
    app.run()
    assert not app.exception and not app.warning
    assert app.dataframe[-1].value["实付查询"].sum() == 40
    assert len(app.dataframe[2].value) == 1
    assert any("最低日召回 —" in c.value for c in app.caption)
    assert app.dataframe[3].value["稳定性"][0] == "无法判断"


def test_report_errors_show_warning_without_substitution(report):
    app = screen()
    assert not app.metric and "docs/event/report.json" in app.warning[0].value
    original = sample()
    for issue in ("dates", "activity", "fixed", "quota", "months", "contrast"):
        study = json.loads(json.dumps(original))
        panel = study["panels"][0]
        if issue == "dates":
            panel["daily"][0]["day"] = "2018-01-01"
        elif issue == "activity":
            study["breakdown"]["counts"]["rl"]["visits"] += 1
        elif issue == "fixed":
            study["breakdown"]["counts"]["static"]["cut_updates"] += 1
        elif issue == "quota":
            panel["summary"]["rl"]["queries"] = 0.
        elif issue == "months":
            study["breakdown"]["by_task"]["sparse"]["month"].popitem()
        else:
            panel["comparisons"][0]["delta"]["fixed_fpr"] = 0.
        report.write_text(json.dumps(study), encoding="utf-8")
        with pytest.raises(ValueError):
            page._load()
    app = screen()
    assert app.warning and not app.metric
