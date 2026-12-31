"""The dashboard keeps the measured alarm rates separate from ROC diagnostics."""
from itertools import product
import json

import pytest
from streamlit.testing.v1 import AppTest

from src.agent_rl.belief import metrics as m
from ui import belief_page as page


def sample():
    days = ("2000-03-01", "2000-04-01")
    rows = []
    for mode, t, p, d, a in product(m.MODES, m.TASKS, m.PROFILES, days, m.POLICIES):
        rl = a == "rl"
        miss = 2 if mode == "rush" and rl and d == days[1] else 1
        q = 120 // m.PROFILES[p]
        rows.append(dict(mode=mode, task=t, profile=p, day=d, seed=11, tape=709, policy=a,
                         n=50, positive=10, full_n=120, full_positive=30, quota=q, queries=q,
                         miss=miss, full_miss=miss+1, false_alarm=10-int(rl), full_false_alarm=22-int(rl),
                         ticks=10-int(rl), full_ticks=20-int(rl),
                         roc_tp=9., roc_fp=20.-2*rl, roc_bg_tp=18., roc_bg_fp=30.))
    return m.summarize(rows, days, (11,), (709,), draws=20)


@pytest.fixture
def report(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    monkeypatch.setattr(page, "REPORT", path)
    return path


def app():
    screen = AppTest.from_string(
        "from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
        default_timeout=60)
    screen.session_state["rl_environment"] = "自适应校准与信念状态"
    screen.run()
    assert not screen.error and not screen.exception
    return screen


def test_primary_candidate_and_paired_rates(report):
    report.write_text(json.dumps(sample()), encoding="utf-8")
    screen = app()
    assert not screen.warning
    assert screen.selectbox[3].value == "主动查询 RL − 自适应监督调度"
    assert len(screen.selectbox[3].options) == len(m.PAIRS)
    assert [v.value for v in screen.metric] == ["90.00%", "95.00%", "-2.500", "-12.00"]
    actual, wins, intervals, matched, roc, daily = [x.value for x in screen.dataframe]
    assert len(actual) == len(matched) == 7
    assert set(wins["稳定通过"]) == {"是"}
    assert actual["未见误报"][0] == "22.50%" and matched["未见误报率"][0] == "45.00%"
    assert intervals["差值"][0] == "-2.500" and roc["差值"][0] == "-5.000"
    assert list(daily["实付查询"]) == [10, 10]
    screen.selectbox[0].select_index(1)
    screen.selectbox[1].select_index(1)
    screen.selectbox[2].select_index(1)
    screen.run()
    assert not screen.warning and not screen.exception
    assert screen.metric[0].value == "85.00%"
    assert screen.dataframe[0].value["未见最低日召回"][0] == "80.00%"
    assert list(screen.dataframe[1].value["稳定通过"])[-3:] == ["否", "是", "否"]
    assert list(screen.dataframe[-1].value["实付查询"]) == [20, 20]
    screen.selectbox[3].select("自适应监督调度 − 排序基线")
    screen.run()
    assert screen.metric[0].value == "90.00%" and float(screen.metric[2].value) == 0.


def test_missing_and_corrupt_panel(report):
    screen = app()
    assert "docs/belief/report.json" in screen.warning[0].value and not screen.metric
    study = sample()
    for bad in ("pair", "support", "verdict", "sum", "minimum", "recall", "service", "mode", "interval"):
        obj = json.loads(json.dumps(study))
        panel = obj["panels"][0]
        pair = panel["comparisons"][0]
        if bad == "pair":
            panel["comparisons"].pop()
        elif bad == "support":
            panel["positive"] += 1
        elif bad == "verdict":
            pair["stable_actual"] = False
        elif bad == "sum":
            pair["actual_groups"] -= 1
        elif bad == "minimum":
            panel["recall"]["rl"]["background"]["minimum_day"] = .8
        elif bad == "recall":
            panel["recall"]["info"]["new"]["pooled"] = .7
        elif bad == "service":
            panel["summary"]["erm"]["queries"] += .2
        elif bad == "mode":
            obj["panels"].pop()
        else:
            pair["ci95"]["fixed_bg_fnr"] = [.1, -.1]
        report.write_text(json.dumps(obj), encoding="utf-8")
        with pytest.raises(ValueError):
            page._load()
    screen.run()
    assert screen.warning and not screen.metric and not screen.exception
