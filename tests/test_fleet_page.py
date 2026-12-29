"""Exercise the shared-budget comparison with synthetic panels only."""
import csv

from streamlit.testing.v1 import AppTest

from ui import fleet_page as page


def _app(monkeypatch, folder):
    monkeypatch.setattr(page, "REPORTS", folder)
    app = AppTest.from_string("from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
                              default_timeout=45)
    app.session_state["rl_environment"] = "多船共享预算"
    app.run()
    assert not app.exception and not app.error
    return app


def _reports(folder, *, mismatched=False):
    summary, paired = [], []
    for day, task, budget, baseline in [("2026-06-23", "slow", 2, "quota"),
                                        ("2026-06-29", "sparse", 16, "risk_sl")]:
        common = dict(day=day, task=task, budget=budget)
        delta = 0.05 if budget == 2 else 0
        for name in page.POLICIES:
            summary.append(dict(**common, policy=name, cases=16, fleets=2, positives=4, seeds=2,
                                tapes=3, loss=0.4 + (delta if name == baseline else 0),
                                fnr=0.25, fpr=0.125, queries=0.2, empty=0.25 if budget == 2 else 0,
                                first_loss=0.3, last_loss=0.5))
        paired.append(dict(**common, policy="residual", baseline=baseline, runs=7 if mismatched else 6,
                           delta_loss=delta, loss_lo=delta - 0.02, loss_hi=delta + 0.02,
                           loss_wins=4 if budget == 2 else 0, ties=1 if budget == 2 else 6))
    for filename, rows in (("summary.csv", summary), ("paired.csv", paired)):
        with (folder / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def test_default_and_unconstrained_fleet(monkeypatch, tmp_path):
    _reports(tmp_path)
    app = _app(monkeypatch, tmp_path)
    assert [box.value for box in app.selectbox] == ["2026-06-23", "低速记录", 2, page.POLICIES["quota"]]
    assert [m.value for m in app.metric] == ["+0.0500", "4 / 1 / 1"]
    assert "[+0.0300, +0.0700]" in app.markdown[-1].value
    table = app.dataframe[0].value
    assert list(table["策略"]) == list(page.POLICIES.values())
    assert list(table.iloc[0, 1:]) == ["0.4000", "25.00%", "12.50%", "0.200", "25.00%", "0.3000", "0.5000"]
    for widget, index in zip(app.selectbox, (2, 1, 2, 1)):
        widget.select_index(index)
    app.run()
    assert not app.exception and not app.warning
    assert [m.value for m in app.metric] == ["+0.0000", "0 / 6 / 0"]
    assert "按设计" in app.info[0].value
    assert app.dataframe[0].value["策略"][1] == page.POLICIES["risk_sl"]


def test_missing_and_inconsistent_fleet_panels(monkeypatch, tmp_path):
    app = _app(monkeypatch, tmp_path)
    assert app.warning and not app.metric
    _reports(tmp_path, mismatched=True)
    app.run()
    assert app.warning and not app.metric and not app.exception
