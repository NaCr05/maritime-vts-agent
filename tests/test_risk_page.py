"""The offline risk comparison must pair the selected controls across all three CSVs."""
import csv
from itertools import product

from streamlit.testing.v1 import AppTest

from ui import risk_page as page


def _app(monkeypatch, folder):
    monkeypatch.setattr(page, "REPORTS", folder)
    app = AppTest.from_string("from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
                              default_timeout=45)
    app.session_state["rl_environment"] = "信息价值与风险"
    app.run()
    assert not app.exception and not app.error
    return app


def _reports(folder, *, mismatch=False, positives=3):
    summary, paired, stability = [], [], []
    for split, task, scenario in product(page.SPLITS.values(), page.TASKS.values(), page.SCENARIOS.values()):
        common = dict(split=split, task=task, scenario=scenario, cases=10, positives=positives, seeds=2, tapes=1)
        for name in page.POLICIES:
            delta = 0 if name == "risk_voi" else (-0.2 if name == "rl" else 0.1)
            summary.append(dict(**common, policy=name, loss=0.5 + delta, fnr=0.25 if positives else "",
                                fpr=0.125, queries=1.1, waste=0.35))
            if name != "risk_voi":
                pair = dict(**common, policy="risk_voi", baseline=name)
                paired.append(dict(**pair, delta_loss=delta, loss_lo=delta - 0.02, loss_hi=delta + 0.02))
                stability.append(dict(**pair, runs=3 if mismatch else 2, joint_wins=1 if positives else ""))
    for filename, rows in (("summary", summary), ("paired", paired), ("stability", stability)):
        with (folder / f"{filename}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def test_compare_and_switch_controls(monkeypatch, tmp_path):
    _reports(tmp_path)
    app = _app(monkeypatch, tmp_path)
    assert [s.value for s in app.selectbox] == ["夏季（跨季节）", "低速记录", "常规", "风险约束监督学习"]
    assert [m.value for m in app.metric] == ["+0.1000", "1 / 2 轮"]
    assert "[+0.0800, +0.1200]" in app.markdown[-1].value
    table = app.dataframe[0].value
    assert list(table["策略"]) == list(page.POLICIES.values())
    assert list(table.iloc[0, 1:]) == ["0.5000", "25.00%", "12.50%", "1.100", "0.350", "31.82%"]
    for widget, label in zip(app.selectbox, ("太平洋（跨海域）", "报告稀疏", "高风险", "原始 RL")):
        widget.select(label)
    app.run()
    assert not app.exception and not app.error
    assert app.metric[0].value == "-0.2000"
    assert "45%" in app.caption[-1].value and "15%" in app.caption[-1].value
    assert app.dataframe[0].value["策略"][1] == "原始 RL"


def test_undefined_joint_wins_and_misses(monkeypatch, tmp_path):
    _reports(tmp_path, positives=0)
    app = _app(monkeypatch, tmp_path)
    assert app.metric[-1].value == "—" and app.dataframe[0].value["漏报率"][0] == "—"


def test_missing_or_mismatched_reports(monkeypatch, tmp_path):
    app = _app(monkeypatch, tmp_path)
    assert app.warning and not app.metric
    _reports(tmp_path, mismatch=True)
    app.run()
    assert not app.exception and app.warning and not app.metric
