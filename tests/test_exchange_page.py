"""Exercise the fifteen-day exchange view on synthetic, matched AIS windows."""
from itertools import product

import pytest
from streamlit.testing.v1 import AppTest

from src.agent_rl.exchange import metrics
from ui import exchange_page as page


def _rows():
    for index, profile, policy, seed, tape, ship in product(
            range(len(page.DAYS)), ("tight", "open"), metrics.POLICIES, range(5), range(3), range(8)):
        day, target = page.DAYS[index], ship % 2 == 0
        ref = profile == "tight" and policy == "joint"
        full = profile == "tight" and policy == "exchange"
        # Days 2–5 test one tied run, one tied rate, and gains confined to one zone.
        error = ref
        if index == 1 and seed == tape == 0:
            error = False
        if (index == 2 and target) or (index == 3 and not target):
            error = False
        if index == 4 and ship >= 4:
            error = False
        # Days 6–8 introduce a query, waiting or risk regression. On days 9–15
        # the reference spends more on both resources in both zones.
        if index == 7:
            error = full
        alert = target != error
        calls = int(ship % 4 == 0 and ((full and index == 5) or (ref and index >= 8)))
        tick = int((full and index == 6) or (ref and index >= 8))
        loss = (4 if target else 1) * error + .03 * calls + (.06 if target else .02) * tick
        yield dict(day=day, task="slow", profile=profile, policy=policy, seed=seed, tape=tape,
                   zone=str(ship // 4), vessel=f"{day}-{ship}", arrival=8, target=target,
                   alert=alert, tick=tick, queries=calls, failures=0, loss=loss, peak=4,
                   denied=0, first_query=0 if calls else -1,
                   path="Q" * calls + "W" * tick + ("A" if alert else "C"))


def _app():
    app = AppTest.from_string("from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
                              default_timeout=45)
    app.session_state["rl_environment"] = "额度交换与时序预测"
    app.run()
    assert not app.exception and not app.error
    return app


def test_fifteen_matched_days_and_unlimited_guard(tmp_path, monkeypatch):
    assert len(page.DAYS) == 15 and page.DAYS == tuple(sorted(set(page.DAYS)))
    assert {"2026-07-11", "2026-08-09", "2026-09-06"}.issubset(page.DAYS)
    assert "2026-08-02" not in page.DAYS
    assert page.DAYS[-3:] == ("2026-09-27", "2026-09-28", "2026-09-30")
    assert tuple(page.POLICIES) == metrics.POLICIES
    assert page.FOCAL == metrics.FOCAL == "exchange"
    assert page.REFERENCE == metrics.REFERENCE == "joint"
    monkeypatch.setattr(page, "REPORTS", tmp_path)
    metrics.report(_rows(), tmp_path, draws=100)
    app = _app()
    assert not app.warning
    assert [m.value for m in app.metric] == ["+2.5000", "+100.00", "+100.00", "+0.00", "+0.000"]
    results, dates = [table.value for table in app.dataframe]
    assert len(results) == 9
    assert list(results["策略"][:2]) == [page.POLICIES[n] for n in ("exchange", "joint")]
    assert list(dates["日期（UTC）"]) == list(page.DAYS)
    assert list(dates["联合获胜"]) == ["15 / 15", "14 / 15", "0 / 15", "0 / 15", "15 / 15",
                                  "0 / 15", "0 / 15", "0 / 15"] + ["15 / 15"] * 7
    assert list(dates["区间达标"]) == ["是"] * 2 + ["否"] * 6 + ["是"] * 7
    assert list(dates["通过"]) == ["是"] + ["否"] * 7 + ["是"] * 7
    assert any("8 / 15 天" in item.value for item in app.markdown)
    assert dates["五项达标"][7] == "0 / 15"

    app.selectbox[0].select("2026-09-28")
    app.run()
    assert not app.exception and not app.warning
    assert [m.value for m in app.metric][-2:] == ["+10.00", "+0.250"]
    app.selectbox[3].select(page.POLICIES["imitation"])
    app.run()
    assert not app.exception and not app.warning
    assert app.dataframe[0].value["策略"][1] == page.POLICIES["imitation"]
    assert any("上轮多船信用分配" in c.value and "CVaR90" in c.value for c in app.caption)
    assert all(r == "否" for r in app.dataframe[1].value["通过"])

    app.selectbox[2].select_index(2)
    app.run()
    assert not app.exception and not app.warning
    assert "风险监督" in app.info[0].value
    assert len(app.dataframe) == 1 and "五项达标轮数" not in app.dataframe[0].value


def test_missing_or_inconsistent_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(page, "REPORTS", tmp_path)
    app = _app()
    assert app.warning and not app.metric
    metrics.report(_rows(), tmp_path, draws=10)
    original = page._rows

    def damaged(name, day, *keys):
        rows = original(name, day, *keys)
        if name == "paired" and day == page.DAYS[-1]:
            rows["joint"]["fnr_wins"] = "14"
        return rows

    monkeypatch.setattr(page, "_rows", damaged)
    app.run()
    assert app.warning and not app.exception and len(app.dataframe) == 1
    with pytest.raises(ValueError, match="joint wins"):
        page._comparison(page.DAYS[-1], "slow", "tight", "joint")
    app.selectbox[0].select(page.DAYS[-1])
    app.run()
    assert app.warning and not app.exception and not app.metric
