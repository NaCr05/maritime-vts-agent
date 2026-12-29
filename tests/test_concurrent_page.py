"""Exercise the concurrent scheduler with synthetic reports only."""
import csv

from streamlit.testing.v1 import AppTest

from ui import concurrent_page as page


def _app(monkeypatch, folder):
    monkeypatch.setattr(page, "REPORTS", folder)
    app = AppTest.from_string("from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
                              default_timeout=45)
    app.session_state["rl_environment"] = "多船并发调度"
    app.run()
    assert not app.exception and not app.error
    return app


def _reports(folder, *, mismatch=False):
    summary, paired = [], []
    for day, task, profile, baseline in [("2026-03-11", "slow", "tight", "local"),
                                         ("2026-06-30", "sparse", "open", "risk_sl")]:
        common = dict(day=day, task=task, profile=profile)
        delta = 0.04 if profile == "tight" else 0
        for name in page.POLICIES:
            summary.append(dict(**common, policy=name, cases=12, zones=3, positives=4, seeds=2,
                                tapes=3, loss=0.3 + (delta if name == baseline else 0), fnr=0.25,
                                fpr=0.125, queries=0.4, failures=0.05, delay_minutes=20, concurrent=0.8,
                                denied=0.02, early=0.3, proactive=0.1, deferred=0.05, skipped=0.12))
        paired.append(dict(**common, policy="residual", baseline=baseline, runs=7 if mismatch else 6,
                           delta_loss=delta, loss_lo=delta / 2, loss_hi=delta * 1.5,
                           loss_wins=5 if delta else 0, ties=1 if delta else 6))
    for filename, rows in (("summary.csv", summary), ("paired.csv", paired)):
        with (folder / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def test_local_and_open_concurrent_comparisons(monkeypatch, tmp_path):
    _reports(tmp_path)
    app = _app(monkeypatch, tmp_path)
    assert [m.value for m in app.metric] == ["+0.0400", "5 / 1 / 0"]
    assert any("[+0.0200, +0.0600]" in m.value for m in app.markdown)
    assert list(app.dataframe[0].value["策略"]) == list(page.POLICIES.values())
    assert app.dataframe[1].value["提前或新增"][0] == "10.00%"
    for widget, index in zip(app.selectbox, (3, 1, 2, 2)):
        widget.select_index(index)
    app.run()
    assert not app.exception and not app.warning
    assert [m.value for m in app.metric] == ["+0.0000", "0 / 6 / 0"]
    assert "按设计" in app.info[0].value
    assert app.dataframe[0].value["策略"][1] == page.POLICIES["risk_sl"]


def test_timeline_reports_balances_and_rejects_corruption(monkeypatch, tmp_path):
    from runpy import run_path

    timeline = run_path(str(page.REPORTS / "traffic.py"))["timeline"]
    ships = {"c0001": ("N32W076", 7), "c0002": ("N32W076", 9)}
    samples = {("11", "29", "c0001"): {"local": (3, "QC"), "residual": (0, "C")},
               ("11", "29", "c0002"): {"local": (0, "C"), "residual": (3, "QC")}}
    rows = list(timeline("2026-03-11", "slow", "tight", ships, samples))
    assert len(rows) == 6
    assert rows[1]["local_ships"] == "0001" and rows[3]["residual_ships"] == "0002"
    _reports(tmp_path)

    def save():
        with (tmp_path / "timeline.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    save()
    app = _app(monkeypatch, tmp_path)
    ledger = app.dataframe[2].value
    assert list(ledger["UTC"])[1:4] == ["01:10", "01:20", "01:30"]
    assert ledger["当前收益 · 额度"][1] == "1 → 0"
    assert ledger["跨船规划 · 额度"][3] == "1 → 0"
    rows[2]["local_before"] = 1
    save()
    app.run()
    assert app.warning and not app.exception


def test_missing_and_inconsistent_concurrent_panels(monkeypatch, tmp_path):
    app = _app(monkeypatch, tmp_path)
    assert app.warning and not app.metric
    _reports(tmp_path, mismatch=True)
    app.run()
    assert app.warning and not app.metric and not app.exception
