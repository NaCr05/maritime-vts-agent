"""Exercise the world-model panel on synthetic results only."""
import csv

from streamlit.testing.v1 import AppTest

from ui import world_page as page


def _app(monkeypatch, folder):
    monkeypatch.setattr(page, "REPORTS", folder)
    app = AppTest.from_string("from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
                              default_timeout=45)
    app.session_state["rl_environment"] = "世界模型与约束 RL"
    app.run()
    assert not app.exception and not app.error
    return app


def _reports(folder, *, mismatch=False):
    summary, paired = [], []
    for day, task, profile, baseline in [("2026-02-08", "slow", "tight", "exogenous"),
                                         ("2026-06-11", "sparse", "open", "risk_sl")]:
        common = dict(day=day, task=task, profile=profile)
        limited = profile != "open"
        limits = (0.2, 25, 0.32, 1, 5) if limited else ("",) * 5
        for name in page.POLICIES:
            other = limited and name == baseline
            summary.append(dict(**common, policy=name, cases=20, zones=3, positives=4, seeds=2,
                                tapes=3, loss=0.36 if other else 0.32, fnr=0.22 if other else 0.20,
                                fpr=0.15, queries=0.3, failures=0.04, delay_minutes=21, query_cost=0.009,
                                **dict(zip((*page.CAPS, "feasible", "feasible_runs"), limits))))
        delta = 0.04 if limited else 0
        paired.append(dict(**common, policy="world_crl", baseline=baseline, runs=6, delta_loss=delta,
                           loss_lo=0, loss_hi=delta * 2, loss_wins=5 if limited else 0,
                           ties=1 if limited else 6, delta_fnr=delta / 2, fnr_lo=0, fnr_hi=delta,
                           fnr_wins=4 if limited else 0, joint_wins=(5 if mismatch else 3) if limited else ""))
    for filename, rows in (("summary.csv", summary), ("paired.csv", paired)):
        with (folder / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def test_joint_wins_limits_and_open_guard(monkeypatch, tmp_path):
    _reports(tmp_path)
    app = _app(monkeypatch, tmp_path)
    assert [m.value for m in app.metric] == ["+0.0400", "+2.00", "3 / 6"]
    assert list(app.dataframe[0].value["上限"]) == ["20.00%", "25.00", "0.320"]
    assert app.dataframe[1].value["每船查询成本"][0] == "0.00900"
    assert any("0.00960" in c.value for c in app.caption)
    assert any("跨日记录不全" in w.value for w in app.warning)
    for widget, index in zip(app.selectbox, (4, 1, 2, 5)):
        widget.select_index(index)
    app.run()
    assert not app.exception and not app.warning
    assert "保护逻辑" in app.info[0].value
    assert [m.value for m in app.metric] == ["+0.0000", "+0.00"]
    assert app.dataframe[0].value["策略"][1] == page.POLICIES["risk_sl"]
    assert "达标轮数" not in app.dataframe[0].value


def test_missing_or_impossible_joint_results(monkeypatch, tmp_path):
    app = _app(monkeypatch, tmp_path)
    assert app.warning and not app.metric
    _reports(tmp_path, mismatch=True)
    app.run()
    assert app.warning and not app.metric and not app.exception


def test_cross_day_success_requires_both_intervals_and_every_joint_win(monkeypatch):
    def compare(day, *_):
        i = page.DAYS.index(day)
        focal = dict(fpr=.22, fpr_cap=.25, queries=.31, query_cap=.32, delay_minutes=43,
                     delay_cap=42 if i == 4 else 45, feasible="0" if i == 4 else "1")
        paired = dict(loss_lo=.01 if i != 1 else 0, fnr_lo=.02 if i != 2 else -.01,
                      delta_loss=.03, delta_fnr=.04, joint_wins=15 if i < 3 else 14, runs=15)
        return [], focal, paired

    monkeypatch.setattr(page, "_comparison", compare)
    rows = page._across_days("slow", "tight", "myopic")
    assert [r["通过"] for r in rows] == ["是", "否", "否", "否", "否"]
    assert rows[-1]["均值约束"] == "延迟"
