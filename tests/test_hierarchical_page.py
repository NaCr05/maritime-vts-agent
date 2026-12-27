"""An archived manager choice becomes visible only after its first paid call."""
import json
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from src.agent_rl.multitool.env import Case, Question
from ui import hierarchical_page as page


def _start(monkeypatch, rows):
    source = Mock()
    source.read_text.return_value = json.dumps(rows)
    monkeypatch.setattr(page, "EXAMPLES", source)
    app = AppTest.from_string("from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
                              default_timeout=45)
    app.session_state["rl_environment"] = "NOAA 分层决策"
    app.run()
    assert not app.error and not app.exception
    return app


def test_noaa_examples_are_optional(monkeypatch):
    app = _start(monkeypatch, [])
    assert "examples.json" in app.info[0].value and not app.slider


def test_visible_rounds_failure_cost_and_switching_policies(monkeypatch):
    # First voyage sections force overlap. The first anomaly needs a paid
    # alignment, which always fails, followed by a two-credit backup.
    def case(kind, first):
        return Case((801,), "2026-06", Question(kind, (20,) * 6),
                    (first | (1023 << 10), 0, 0, 1 | (1 << 10), 0, 0))

    pair = case("anomaly", 1), case("voyage", 1023)
    monkeypatch.setattr(page, "load", lambda: {"summer": [pair]})
    hrl = dict(split="summer", vessel="801", budget=7, seed=0, tape=29, failure=1.0, policy="hrl",
               calls=6, credits=7, decision="yes/yes", certified=True,
               route=[["voyage", 4, [6, 7]], ["anomaly", 2, [0, 0]], ["joint", 3, [0, 1]]])
    sl = dict(hrl, policy="manager_sl", calls=7, certified=False, decision=None,
              route=[["joint", 7, [2, 3, 4, 5, 6, 7, 0]]])
    app = _start(monkeypatch, [hrl, sl])

    def body():
        assert not app.exception and not app.warning
        return app.get("html")[0].proto.body

    assert "第 1 轮" not in body() and not app.success
    app.slider[0].set_value(2).run()
    assert "上限 4，已用 2，未用 2" in app.markdown[-1].value
    assert "剩余预算 5 / 7" in app.caption[-1].value
    assert "第 2 轮" not in body() and "第 2 轮" not in app.markdown[-1].value
    app.slider[0].set_value(4).run()
    assert "对齐失败" in body() and "第 3 轮" not in body() and not app.success
    app.slider[0].set_value(5).run()
    assert "第 3 轮 · 联合核查" in body() and "第 1 段 · 备用核查" in body()
    assert "上限 3，已用 2，未用 1" in app.markdown[-1].value and not app.success
    app.slider[0].set_value(6).run()
    assert "0.86" in app.success[0].value and "累计消耗 7" in app.caption[-1].value
    app.selectbox("noaa_case").select(app.selectbox[0].options[1]).run()
    assert not app.success and "第 1 轮" not in body()
    app.slider[0].set_value(7).run()
    assert "证据不足" in app.info[0].value and "第 2 轮" not in body()
