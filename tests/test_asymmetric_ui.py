"""Exercise the risk page on synthetic records only."""
from itertools import product
import json

import pytest
from streamlit.testing.v1 import AppTest

from src.agent_rl.asymmetric import metrics
from ui import asymmetric_page as page


def _report(forward=False):
    studies = {}
    tasks, profiles = ("slow", "sparse"), ("tight", "medium")
    seeds, tapes, policies = (1, 2), (3, 4), tuple(page.POLICIES)
    for study in ("retrospective", "forward") if forward else ("retrospective",):
        days = ("2000-01-01", "2000-01-02") if study == "retrospective" else ("2000-03-01",)
        studies[study] = {}
        for mode in page.MODES:
            rows = []
            for d, t, p, seed, tape, name in product(days, tasks, profiles, seeds, tapes, policies):
                focal = name == page.FOCAL
                pos = 4 if t == "slow" else 0
                quota = 4 if p == "tight" else 8
                active = quota // 2
                if mode == "free" or (mode == "paced" and focal):
                    active += 1
                miss = (1 if focal else 2) if pos else 0
                tp = pos - miss
                exits = int(focal and bool(pos))
                rows.append(dict(day=d, task=t, profile=p, seed=seed, tape=tape, policy=name,
                                 n=10, positive=pos, quota=quota, queries=quota, mandatory=quota-active,
                                 failures=0, loss=8 if focal else 9, miss=miss, false_alarm=1 if focal else 2,
                                 ticks=18 if focal else 19, positive_ticks=2*pos, detected_ticks=2*tp,
                                 by30=tp, exits=2*exits, clear_exits=exits, alert_exits=exits,
                                 early_misses=exits, early_false=0))
            studies[study][mode] = metrics.summarize(rows, days, tasks, profiles, seeds, tapes,
                                                    policies, draws=100, matched=mode == "matched")
    return {"studies": studies}


def _app():
    app = AppTest.from_string("from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
                              default_timeout=45)
    app.session_state["rl_environment"] = "风险早停与主动查询配平"
    app.run()
    assert not app.exception and not app.error
    return app


@pytest.fixture
def report(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    monkeypatch.setattr(page, "REPORT", path)
    return path


def test_matched_summary_risk_and_soft_baseline(report):
    report.write_text(json.dumps(_report(), allow_nan=False), encoding="utf-8")
    app = _app()
    assert not app.warning and "离线" in app.info[0].value
    assert app.radio[0].options.index("列表排序与提前终止") < app.radio[0].options.index("风险早停与主动查询配平")
    assert app.selectbox[0].options == [page.STUDIES["retrospective"]]
    assert app.selectbox[4].value == page.POLICIES["soft_risk"]
    assert [m.value for m in app.metric] == ["-25.00", "-16.67", "-1.000", "-0.10000"]
    assert any("联合达标 8 / 8 组" in c.value for c in app.caption)
    summary, exits, controls, daily = [table.value for table in app.dataframe]
    assert len(summary) == len(exits) == 8 and len(controls) == 7 and len(daily) == 2
    assert list(summary["策略"][:2]) == [page.POLICIES[k] for k in (page.FOCAL, "soft_risk")]
    assert set(summary["主动查询比例"]) == {"50.00%"}
    assert exits["提前放行中漏报占比"][0] == "100.00%"
    assert exits["提前报警中误报占比"][0] == "0.00%"
    assert exits["提前报警中误报占比"][1] == "—"
    assert exits["30 分钟内检出率"][0] == "75.00%"
    assert set(exits["检出延迟（分钟）"]) == {"20.000"}
    assert set(controls["稳定通过"]) == {"是"}


def test_dynamic_study_modes_and_undefined_rates(report):
    report.write_text(json.dumps(_report(forward=True), allow_nan=False), encoding="utf-8")
    app = _app()
    app.selectbox[0].select(page.STUDIES["forward"])
    app.selectbox[1].select(page.MODES["paced"])
    app.selectbox[2].select_index(1)
    app.selectbox[3].select_index(1)
    app.selectbox[4].select(page.POLICIES["local_risk"])
    app.run()
    assert not app.exception and not app.warning and not app.info
    summary, exits, controls, daily = [table.value for table in app.dataframe]
    assert summary["策略"][1] == page.POLICIES["local_risk"]
    assert set(summary["主动查询比例"]) == {"62.50%", "50.00%"}
    assert app.metric[0].value == "—" and set(exits["检出延迟（分钟）"]) == {"—"}
    assert set(controls["稳定通过"]) == {"否"} and set(controls["主动次数相同组数"]) == {0}
    assert list(daily["日期（UTC）"]) == ["2000-03-01"] and daily["各策略查询次数"][0] == 8
    app.selectbox[1].select(page.MODES["free"]).run()
    assert not app.exception and not app.warning and not app.info
    assert set(app.dataframe[0].value["主动查询比例"]) == {"62.50%"}


def test_reject_missing_report_and_inconsistent_matching(report):
    app = _app()
    assert "docs/asymmetric/report.json" in app.warning[0].value and not app.metric
    for field in ("matched_groups", "active_share", "queries", "early_miss_rate", "matched", "stable"):
        data = _report()
        study = data["studies"]["retrospective"]["matched"]
        panel = study["panels"][0]
        if field == "matched_groups":
            panel[field] -= 1
        elif field == "matched":
            study["definitions"][field] = False
        elif field == "stable":
            panel["paired"]["soft_risk"][field] = False
        else:
            panel["summary"]["soft_risk"][field] = .25 if field == "active_share" else 1.5
        report.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError):
            page._load()
    app.run()
    assert app.warning and not app.exception and not app.metric
