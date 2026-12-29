"""Render matched and operational results with a small synthetic scheduling report."""
from itertools import product
import json

import pytest
from streamlit.testing.v1 import AppTest

from src.agent_rl.scheduling import metrics
from ui import scheduling_page as page


def _sample():
    days, seeds, tapes = ("2000-05-01", "2000-06-01"), (1, 2, 3, 4, 5), (7,)
    rows, choices = [], {}
    for task, profile, day, seed, tape, policy in product(
            page.TASKS.values(), page.PROFILES.values(), days, seeds, tapes, page.POLICIES):
        accepted = task == "slow"
        choices[task, profile, seed] = accepted
        improved = policy == "robust" or (policy == "safe" and accepted)
        quota = 2 if profile == "tight" else 4
        ticks = 19 if improved else 20
        rows.append(dict(task=task, profile=profile, day=day, seed=seed, tape=tape, policy=policy,
                         n=10, positive=5, full_n=24, full_positive=10, ticks=ticks, full_ticks=ticks + 14,
                         miss=1, false_alarm=2, full_miss=2, full_false_alarm=4, queries=quota, quota=quota,
                         roc_tp=4.5, roc_fp=1 if improved else 2, roc_bg_tp=5 if policy == "myopic" else 4,
                         roc_bg_fp=1))
    return metrics.summarize(rows, days, seeds, tapes, choices, draws=100)


@pytest.fixture
def report(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    monkeypatch.setattr(page, "REPORT", path)
    return path


def _app():
    app = AppTest.from_string("from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
                              default_timeout=45)
    app.session_state["rl_environment"] = "固定召回与安全调度"
    app.run()
    assert not app.exception and not app.error
    return app


def test_scheduling_interpolation_and_fixed_cutoff(report):
    report.write_text(json.dumps(_sample(), allow_nan=False), encoding="utf-8")
    app = _app()
    assert not app.warning and app.selectbox[2].value == "安全改进策略 − 监督调度"
    assert [m.value for m in app.metric] == ["-20.000", "-60.00", "+0.000", "+0.000"]
    assert "启用 5 个" in app.info[0].value
    criteria, matched, fixed, intervals, deployed, daily = [t.value for t in app.dataframe]
    assert set(criteria["稳定通过"]) == {"是"} and set(criteria["配对组"]) == {"10 / 10"}
    assert matched["未见误报率"][0] == "20.00%" and fixed["未见误报率"][0] == "40.00%"
    assert fixed["未见召回率"][0] == "80.00%"
    assert intervals["95% 上界"][0] == "-20.000" and set(deployed["差值"]) == {"+0.000"}
    assert list(daily["实付查询"]) == [2, 2]
    app.selectbox[2].select("长期鲁棒调度 − 单步鲁棒调度")
    app.run()
    assert not app.warning and not app.exception
    assert app.metric[2].value == "+20.000"
    assert list(app.dataframe[0].value["稳定通过"]) == ["是", "是", "否", "是", "否"]


def test_scheduling_complete_fallback_is_no_gain(report):
    report.write_text(json.dumps(_sample()), encoding="utf-8")
    app = _app()
    app.selectbox[0].select_index(1)
    app.selectbox[1].select_index(1)
    app.run()
    assert not app.warning and not app.exception
    assert "启用 0 个" in app.info[0].value and "5 个回退" in app.info[0].value
    assert list(app.dataframe[0].value["稳定通过"]) == ["否", "否", "是", "是", "否"]
    assert list(app.dataframe[-1].value["实付查询"]) == [4, 4]


def test_scheduling_missing_or_inconsistent_report(report):
    app = _app()
    assert "docs/scheduling/report.json" in app.warning[0].value and not app.metric
    for key in ("target", "stable", "budget", "ci", "accepted", "fallback"):
        raw = _sample()
        panel = raw["panels"][0]
        pair = panel["comparisons"][0]
        if key == "target":
            raw[key] = .85
        elif key == "stable":
            pair[key] = not pair[key]
        elif key == "budget":
            panel["summary"]["greedy"]["queries"] = .1
        elif key == "ci":
            pair["ci95"]["fixed_bg_fpr"] = [.2, -.2]
        else:
            panel["accepted"] = 6 if key == "accepted" else 0
        report.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ValueError):
            page._load()
    app.run()
    assert app.warning and not app.exception and not app.metric
