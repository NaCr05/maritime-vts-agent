"""Synthetic dashboard checks. Never require raw AIS or a fitted Transformer."""
from itertools import product
import json

import pytest
from streamlit.testing.v1 import AppTest

from src.agent_rl.utility import metrics as m
from ui import utility_page as page


def sample(grouped=False):
    days = ("2000-03-01", "2000-03-02")
    rows = []
    for z, t, p, d, a in product(m.MODES, m.TASKS, m.PROFILES, days, m.POLICIES):
        rl = a == "rl"
        miss = 1 + int(rl and z == "rush" and d == days[1])
        false = 32 - int(rl) + 2*(z == "rush")
        quota = 120 // m.PROFILES[p]
        rows.append(dict(mode=z, task=t, profile=p, day=d, seed=11, tape=701, policy=a,
                         n=50, positive=10, full_n=120, full_positive=30,
                         quota=quota, queries=quota, miss=miss, full_miss=miss + 1,
                         false_alarm=false, full_false_alarm=false+40,
                         ticks=10-int(rl), full_ticks=20-int(rl),
                         roc_tp=9., roc_fp=20.-2*rl, roc_bg_tp=18., roc_bg_fp=30.))
    result = m.summarize(rows, days, (11,), (701,), draws=20)
    if grouped:
        subset = [r for r in rows if r["day"] == days[0]]
        paired = m.summarize(subset, days[:1], (11,), (701,), draws=20)
        result["panels"] = [p for p in result["panels"] if p["mode"] == "day"] + [
            p for p in paired["panels"] if p["mode"] == "rush"]
    return result


@pytest.fixture
def report(tmp_path, monkeypatch):
    path = tmp_path/"report.json"
    monkeypatch.setattr(page, "REPORT", path)
    rules = {}
    for t, p in product(m.TASKS, m.PROFILES):
        rules[t+"-"+p] = {
            a: dict(feasible=a == "dual", threshold=.15, support={
                g: dict(fpr=.78 if a == "dual" else .81, fnr=.06)
                for g in ("new", "background")}) for a in ("gru", "plain", "dual")}
    data = dict(signature=dict(target=.9, cap=.8), rules=rules)
    (tmp_path/"calibration.json").write_text(json.dumps(data), encoding="utf-8")
    return path


def app():
    screen = AppTest.from_string(
        "from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
        default_timeout=60)
    screen.session_state["rl_environment"] = "决策收益与双重约束"
    screen.run()
    assert not screen.error and not screen.exception
    return screen


def test_actual_limits_calibration_and_roc_are_distinct(report):
    report.write_text(json.dumps(sample()), encoding="utf-8")
    screen = app()
    assert not screen.warning
    assert screen.selectbox[3].value == "决策收益 RL − 区域 Transformer 双约束监督调度"
    assert len(screen.selectbox[3].options) == len(m.PAIRS)
    assert any("80%" in c.value for c in screen.caption)
    assert [v.value for v in screen.metric] == ["90.00%", "77.50%", "95.00%", "80.00%"]
    actual, intervals, wins, calibration, matched, roc, daily = [x.value for x in screen.dataframe]
    assert len(actual) == len(matched) == 8
    assert actual["稳定达标"][0] == "是" and actual["未见误报"][0] == "77.50%"
    assert actual["未见报警占比"][0] == "80.00%" and actual["背景报警占比"][0] == "84.29%"
    assert matched["未见误报率"][0] == "45.00%"
    assert intervals["差值"][0] == "-2.500" and roc["差值"][0] == "-5.000"
    assert list(calibration["校准可行"]) == ["否", "否", "是"]
    assert set(wins["稳定通过"]) == {"是"}
    assert list(daily["实付查询"]) == [10, 10]
    for box in screen.selectbox[:3]:
        box.select_index(1)
    screen.run()
    assert not screen.warning and not screen.exception
    assert screen.metric[0].value == "85.00%" and screen.metric[1].value == "82.50%"
    assert screen.dataframe[0].value["总体达标"][0] == "否"
    assert list(screen.dataframe[-1].value["实付查询"]) == [20, 20]
    assert any("未通过" in x.value for x in screen.markdown)
    screen.selectbox[3].select_index(2)
    screen.run()
    assert screen.metric[0].value == "90.00%" and screen.metric[1].value == "85.00%"
    assert screen.dataframe[0].value["策略"][0] == "单步决策收益"


def test_dual_day_stress_and_missing_calibration(report):
    report.write_text(json.dumps(sample(grouped=True)), encoding="utf-8")
    report.with_name("calibration.json").unlink()
    screen = app()
    screen.selectbox[0].select_index(1)
    screen.run()
    assert any("双日组" in c.value for c in screen.caption)
    assert "calibration.json" in screen.warning[0].value
    assert len(screen.metric) == 4 and len(screen.dataframe[-1].value) == 1


def test_missing_or_inconsistent_utility_report(report):
    screen = app()
    assert "docs/utility/report.json" in screen.warning[0].value and not screen.metric
    study = sample()
    for bad in ("cap", "pair", "constraint", "quota", "support", "interval", "maximum", "limit"):
        obj = json.loads(json.dumps(study))
        panel = obj["panels"][0]
        pair = panel["comparisons"][0]
        if bad == "cap":
            obj["fpr_cap"] = .99
        elif bad == "pair":
            pair["stable_constrained"] = False
        elif bad == "constraint":
            panel["constraints"]["rl"]["stable"] = False
        elif bad == "quota":
            panel["summary"]["erm"]["queries"] += .1
        elif bad == "support":
            panel["n"] += 1
        elif bad == "interval":
            pair["ci95"]["fixed_fpr"] = [.3, .2]
        elif bad == "maximum":
            panel["fpr"]["rl"]["new"]["maximum_day"] = .4
        else:
            panel["fpr"]["rl"]["background"]["stable"] = False
        report.write_text(json.dumps(obj), encoding="utf-8")
        with pytest.raises(ValueError):
            page._load()
    screen.run()
    assert screen.warning and not screen.metric and not screen.exception
