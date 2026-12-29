"""Synthetic two-population reports exercise the new offline dashboard."""
from itertools import product
import json

import pytest
from streamlit.testing.v1 import AppTest

from src.agent_rl.recurrent import metrics
from ui import recurrent_page as page


def _sample():
    days = ("2000-01-01", "2000-01-02")
    tasks, profiles = ("slow", "sparse"), ("tight", "medium")
    seeds, tapes = (1, 2), (3, 4)
    policies = ("soft", "actor_critic", "rec_soft", "rec_ac", "extra", "rec_dual")
    rows = []
    for day, task, profile, seed, tape, name in product(days, tasks, profiles, seeds, tapes, policies):
        focal = name == page.FOCAL
        quota = 4 if profile == "tight" else 8
        pos = 4 if task == "slow" else 0
        bg_pos = 5 if task == "slow" else 0
        miss = (1 if focal else 2) if pos else 0
        # The constrained arm ties its primary control on background outcomes.
        # Against rec_ac it improves all three held-out metrics yet harms the background.
        bg_miss = int(name != "rec_ac" and bg_pos > 0)
        fp, ticks = (1, 18) if focal else (2, 19)
        rows.append(dict(day=day, task=task, profile=profile, seed=seed, tape=tape, policy=name,
                         n=10, positive=pos, miss=miss, false_alarm=fp, ticks=ticks,
                         full_n=20, full_positive=pos + bg_pos, full_miss=miss + bg_miss,
                         full_false_alarm=fp + 2, full_ticks=ticks + 30, full_positive_ticks=10 if pos else 0,
                         quota=quota, queries=quota, active=quota, failures=1,
                         scored_queries=2 if focal else 3, loss=8 if focal else 9))
    return metrics.summarize(rows, days, tasks, profiles, seeds, tapes, policies, draws=100)


@pytest.fixture
def report(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    monkeypatch.setattr(page, "REPORT", path)
    return path


def _app():
    app = AppTest.from_string("from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
                              default_timeout=45)
    app.session_state["rl_environment"] = "循环策略与背景保护"
    app.run()
    assert not app.exception and not app.error
    return app


def test_recurrent_primary_comparison_and_background_protection(report):
    report.write_text(json.dumps(_sample(), allow_nan=False), encoding="utf-8")
    app = _app()
    assert not app.warning and app.selectbox[2].value == page.POLICIES["rec_soft"]
    assert [m.value for m in app.metric] == ["-25.000", "-16.667", "-60.00", "+0.000", "+0.000", "-0.05000"]
    assert any("95% 区间 [-60.00, -60.00]" in c.value for c in app.caption)
    criteria, held, bg, fleet, daily, intervals = [t.value for t in app.dataframe]
    assert list(criteria["达标组"]) == ["8 / 8"] * 4 and set(criteria["稳定通过"]) == {"是"}
    assert list(held["策略"][:2]) == [page.POLICIES[k] for k in ("rec_dual", "rec_soft")]
    assert held["漏报率"][0] == "25.00%" and bg["漏报率"][0] == "20.00%"
    assert list(bg["每船查询"][:2]) == ["0.20000", "0.10000"]
    assert fleet["漏报率"][0] == "22.22%" and set(fleet["每船查询"]) == {"0.20000"}
    assert list(daily["每策略实付查询"]) == [4, 4]
    assert intervals["95% 上界"][2] == "+0.10000"
    assert any("每策略每轮实付查询 8 次" in m.value for m in app.markdown)
    app.selectbox[2].select(page.POLICIES["rec_ac"])
    app.run()
    assert not app.warning and not app.exception
    assert app.metric[3].value == "+20.000"
    assert list(app.dataframe[0].value["稳定通过"]) == ["是", "是", "否", "否"]
    assert any("联合稳定性检验未通过" in m.value for m in app.markdown)


def test_recurrent_extra_policy_and_missing_support(report):
    report.write_text(json.dumps(_sample(), allow_nan=False), encoding="utf-8")
    app = _app()
    app.selectbox[0].select_index(1)
    app.selectbox[1].select_index(1)
    app.selectbox[2].select("extra")
    app.run()
    assert not app.warning and not app.exception
    assert app.metric[0].value == app.metric[3].value == "—"
    criteria, held, bg, fleet, daily, _ = [t.value for t in app.dataframe]
    assert held["策略"][1] == "extra"
    assert set(held["漏报率"]) == set(bg["漏报率"]) == set(fleet["漏报率"]) == {"—"}
    assert list(criteria["稳定通过"]) == ["是", "否", "否", "否"]
    assert list(daily["每策略实付查询"]) == [8, 8]


def test_recurrent_missing_and_damaged_evidence(report):
    app = _app()
    assert "docs/recurrent/report.json" in app.warning[0].value and not app.metric
    for key in ("bg_fnr", "bg_queries", "quota", "stable_protected", "protected", "ci"):
        source = _sample()
        panel = source["panels"][0]
        pair = panel["paired"]["rec_soft"]
        if key == "quota":
            panel[key] += 1
        elif key == "stable_protected":
            pair[key] = False
        elif key == "protected":
            pair["group_wins"][key] = 0
        elif key == "ci":
            pair["ci95"]["bg_fpr"] = [.1, -.1]
        else:
            panel["daily"][0]["summary"]["rec_soft"][key] = .4
        report.write_text(json.dumps(source), encoding="utf-8")
        with pytest.raises(ValueError):
            page._load()
    app.run()
    assert app.warning and not app.exception and not app.metric
