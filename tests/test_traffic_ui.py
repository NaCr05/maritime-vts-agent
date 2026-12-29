"""Exercise the full-traffic report without loading any real AIS data."""
from itertools import product
import json

import pytest
from streamlit.testing.v1 import AppTest

from src.agent_rl.traffic import metrics
from ui import traffic_page as page


def _sample():
    days = ("2000-01-01", "2000-01-02")
    tasks, profiles = ("slow", "sparse"), ("tight", "medium")
    seeds, tapes = (1, 2), (3, 4)
    policies = ("greedy", "soft", "myopic", "extra", page.FOCAL)
    rows = []
    for day, task, profile, seed, tape, name in product(days, tasks, profiles, seeds, tapes, policies):
        focal = name == page.FOCAL
        quota = 4 if profile == "tight" else 8
        n = 10
        pos = 4 if task == "slow" else 0
        miss = (1 if focal else 2) if pos else 0
        fp, ticks = (1, 18) if focal else (2, 19)
        rows.append(dict(day=day, task=task, profile=profile, seed=seed, tape=tape, policy=name,
                         n=n, positive=pos, miss=miss, false_alarm=fp, ticks=ticks,
                         full_n=20, full_positive=pos + 5, full_miss=miss + 1, full_false_alarm=fp + 2,
                         full_ticks=ticks + 30, full_positive_ticks=10, quota=quota, queries=quota,
                         active=quota // 2, failures=1, scored_queries=2 if focal else 3,
                         loss=8 if focal else 9))
    return metrics.summarize(rows, days, tasks, profiles, seeds, tapes, policies, draws=100)


def _app():
    app = AppTest.from_string("from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
                              default_timeout=45)
    app.session_state["rl_environment"] = "全船流联合调度"
    app.run()
    assert not app.exception and not app.error
    return app


@pytest.fixture
def report(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    monkeypatch.setattr(page, "REPORT", path)
    return path


def test_traffic_populations_and_paired_intervals(report):
    report.write_text(json.dumps(_sample(), allow_nan=False), encoding="utf-8")
    app = _app()
    assert not app.warning
    assert app.selectbox[2].value == page.POLICIES["soft"]
    assert [m.value for m in app.metric] == ["-25.000", "-16.667", "-60.00", "-0.05000"]
    assert any("95% 区间 [-60.00, -60.00]" in c.value for c in app.caption)
    assert any("联合达标 8 / 8 组" in c.value for c in app.caption)
    held, full, controls, daily, allocation = [table.value for table in app.dataframe]
    assert list(held["策略"][:2]) == [page.POLICIES[k] for k in (page.FOCAL, "soft")]
    assert len(full) == len(held) == 5 and len(controls) == 4 and len(daily) == 2
    assert set(held["每船查询"]) == {"0.2000", "0.3000"}
    assert set(full["每船查询"]) == {"0.2000"} and set(full["可选对象的查询占比"]) == {"50.00%"}
    assert held["漏报率"][0] == "25.00%" and full["漏报率"][0] == "22.22%"
    assert set(controls["稳定通过"]) == {"是"}
    assert list(daily["各策略查询次数"]) == [4, 4]
    assert allocation["差值"][0] == "-0.10000" and allocation["95% 上界"][0] == "-0.10000"
    assert any("每轮实际查询 8 次" in m.value for m in app.markdown)


def test_traffic_extra_control_and_undefined_held_out_rate(report):
    report.write_text(json.dumps(_sample(), allow_nan=False), encoding="utf-8")
    app = _app()
    app.selectbox[0].select_index(1)
    app.selectbox[1].select_index(1)
    app.selectbox[2].select("extra")
    app.run()
    assert not app.warning and not app.exception
    assert app.metric[0].value == "—"
    held, full, controls, daily, _ = [table.value for table in app.dataframe]
    assert held["策略"][1] == "extra"
    assert set(held["漏报率"]) == {"—"} and set(full["漏报率"]) == {"20.00%"}
    assert set(controls["稳定通过"]) == {"否"}
    assert list(daily["各策略查询次数"]) == [8, 8]


def test_traffic_reject_inconsistent_and_missing_evidence(report):
    app = _app()
    assert "docs/traffic/report.json" in app.warning[0].value and not app.metric
    for key in ("full_n", "scored_queries", "queries", "stable", "groups", "joint_groups"):
        data = _sample()
        panel = data["panels"][0]
        if key in ("full_n", "groups"):
            panel[key] += 1
        elif key in ("stable", "joint_groups"):
            panel["paired"]["soft"][key] = False if key == "stable" else panel["groups"] + 1
        else:
            panel["daily"][0]["summary"]["soft"][key] = 1.5
        report.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError):
            page._load()
    app.run()
    assert app.warning and not app.exception and not app.metric
