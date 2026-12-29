"""Synthetic report and Streamlit checks for the two-action factorial study."""
from itertools import product
import json

import pytest
from streamlit.testing.v1 import AppTest

from src.agent_rl.nprank import metrics as m
from ui import nprank_page as page


def sample():
    days, seeds, tapes = ("2000-07-01", "2000-08-01"), page.SEEDS, (11,)
    rows, choices = [], {}
    for t, p, d, s, h, a in product(m.TASKS, m.PROFILES, days, seeds, tapes, m.POLICIES):
        choices[t, p, s] = t == "slow"
        action = ("joint" if choices[t, p, s] else "np") if a == "guard" else a
        fp = {"ce": 3., "query": 1., "joint": .5}.get(action, 2.)
        ticks = {"stop": 19, "joint": 18}.get(action, 20)
        quota = 24 // m.PROFILES[p]
        rows.append(dict(task=t, profile=p, day=d, seed=s, tape=h, policy=a,
                         n=10, positive=5, full_n=24, full_positive=10, quota=quota, queries=quota,
                         ticks=ticks, full_ticks=ticks + 14, miss=1, false_alarm=2, full_miss=2,
                         full_false_alarm=4, roc_tp=4.5, roc_fp=fp, roc_bg_tp=4., roc_bg_fp=1.))
    return m.summarize(rows, days, seeds, tapes, choices, draws=100)


@pytest.fixture
def report(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    monkeypatch.setattr(page, "REPORT", path)
    return path


def app():
    screen = AppTest.from_string(
        "from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
        default_timeout=60)
    screen.session_state["rl_environment"] = "等召回反事实调度"
    screen.run()
    assert not screen.error and not screen.exception
    return screen


def test_counterfactual_page(report):
    report.write_text(json.dumps(sample()), encoding="utf-8")
    screen = app()
    assert not screen.warning
    assert screen.selectbox[2].value == "联合调度 − 排序分类 · 监督调度"
    assert len(screen.selectbox[2].options) == len(m.PAIRS)
    assert [v.value for v in screen.metric] == ["-30.000", "-120.00", "+0.000", "+0.000"]
    assert "启用 5 个" in screen.info[0].value
    verdict, fx, matched, fixed, fixed_fx, ci, _, daily = [x.value for x in screen.dataframe]
    assert set(verdict["稳定通过"]) == {"是"}
    assert fx["查询主效应"][0] == "-25.000 [-25.000, -25.000]"
    assert fx["早停主效应"][0].startswith("-5.000 ")
    assert fx["交互效应"][0].startswith("-10.000 ")
    assert fixed_fx["交互效应"][0].startswith("+0.000 ")
    assert len(matched) == 8 and matched["未见误报率"][0] == "10.00%"
    assert fixed["未见召回率"][0] == "80.00%" and ci["差值"][0] == "-30.000"
    assert list(daily["实付查询"]) == [2, 2]
    screen.selectbox[2].select("排序分类 · 监督调度 − 交叉熵 · 监督调度")
    screen.run()
    assert not screen.warning and not screen.exception
    assert [v.value for v in screen.metric[:2]] == ["-20.000", "+0.00"]
    assert screen.dataframe[1].value.equals(fx)


def test_guard_fallback(report):
    report.write_text(json.dumps(sample()), encoding="utf-8")
    screen = app()
    screen.selectbox[0].select_index(1)
    screen.selectbox[1].select_index(1)
    screen.selectbox[2].select("安全回退 − 排序分类 · 监督调度")
    screen.run()
    assert not screen.warning and not screen.exception
    assert "启用 0 个" in screen.info[0].value
    assert list(screen.dataframe[0].value["稳定通过"]) == ["否", "否", "是", "是", "否"]
    assert list(screen.dataframe[-1].value["实付查询"]) == [4, 4]


def test_incomplete_or_invalid_report(report):
    screen = app()
    assert "docs/nprank/report.json" in screen.warning[0].value and not screen.metric
    for bad in ("pair", "verdict", "fallback", "service", "effect", "interval", "cutoff"):
        value = sample()
        panel = value["panels"][0]
        if bad == "pair":
            panel["comparisons"].pop()
        elif bad == "verdict":
            check = panel["comparisons"][0]
            check["stable"] = not check["stable"]
        elif bad == "fallback":
            panel["accepted"] = 0
        elif bad == "service":
            panel["summary"]["stop"]["queries"] += .2
        elif bad == "effect":
            panel["factorial"]["interaction"]["delta"]["fpr"] = .5
        elif bad == "interval":
            panel["factorial"]["query"]["ci95"]["fixed_fnr"] = [.2, -.2]
        else:
            panel["summary"]["ce"]["delay_seconds"] -= 1
        report.write_text(json.dumps(value), encoding="utf-8")
        with pytest.raises(ValueError):
            page._load()
    screen.run()
    assert screen.warning and not screen.exception and not screen.metric
