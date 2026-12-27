"""The replay shows paid observations only after a query and loss only at settlement."""
import json
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from ui import stream_page as page


def _start(monkeypatch, rows):
    source = Mock()
    source.read_text.return_value = json.dumps(rows)
    monkeypatch.setattr(page, "EXAMPLES", source)
    app = AppTest.from_string("from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
                              default_timeout=45)
    app.session_state["rl_environment"] = "动态 AIS 决策"
    app.run()
    assert not app.exception and not app.error
    return app


def _sample():
    details = dict(reports=7, low=6, last=0, silence=1)
    steps = [
        dict(tick=0, bulletin="moving", detail=None, remaining=2, action="query", cost=0.03),
        dict(tick=0, bulletin="moving", detail="failed", remaining=1, action="wait", cost=0.02),
        dict(tick=1, bulletin="below3", detail=None, remaining=1, action="query", cost=0.03),
        dict(tick=1, bulletin="below3", detail=details, remaining=0, action="alert", cost=0),
    ]
    return dict(case_id="s00001", split="summer", task="slow", scenario="nominal", seed=0, tape=29,
                policy="rl", steps=steps, target=True, loss=0.12, slow_minutes=9, report_minutes=17)


def test_stream_examples_are_optional(monkeypatch):
    app = _start(monkeypatch, [])
    assert "examples.json" in app.info[0].value and not app.slider


def test_stream_costs_and_observations_arrive_in_order(monkeypatch):
    app = _start(monkeypatch, [_sample()])

    def history():
        assert not app.exception and not app.warning
        return app.markdown[-1].value

    assert "待决策" in history() and "查询明细" not in history()
    assert "查询失败" not in history() and not app.toggle
    app.slider[0].set_value(1).run()
    assert "查询失败" in history() and "均低于" not in history()
    assert "剩余查询额度 1 次" in app.caption[-1].value and "0.03" in app.caption[-1].value
    app.slider[0].set_value(2).run()
    assert "均低于" in history() and "末次航速" not in history()
    app.slider[0].set_value(3).run()
    assert "低速 6 分钟" in history() and "预警" not in history()
    assert not app.toggle and "0.08" in app.caption[-1].value
    app.slider[0].set_value(4).run()
    assert "预警并结束" in history() and not app.success
    assert all("17 分钟" not in c.value for c in app.caption)
    app.toggle[0].set_value(True).run()
    assert "总损失 0.12" in app.success[0].value and "累计回报 -0.12" in app.success[0].value
    assert "17 分钟" in app.caption[-1].value and "延迟成本 0.04" in app.caption[-1].value
    app.slider[0].set_value(0).run()
    assert not app.toggle and not app.success and "查询失败" not in history()


def test_stop_and_switch_reset_settlement(monkeypatch):
    stop = dict(tick=0, bulletin="moving", detail=None, remaining=2, action="clear", cost=0)
    miss = dict(_sample(), task="sparse", steps=[stop], loss=4.0, slow_minutes=0, report_minutes=2)
    app = _start(monkeypatch, [miss, _sample()])
    assert app.slider[0].max == 8
    app.slider[0].set_value(8).run()
    assert "已执行 1 步" in app.caption[-1].value and not app.warning
    app.toggle[0].set_value(True).run()
    assert "漏报" in app.warning[0].value and "4.00" in app.warning[0].value
    app.selectbox[0].select(app.selectbox[0].options[1]).run()
    assert not app.exception and not app.warning and not app.toggle
    assert app.slider[0].value == 0 and app.slider[0].max == 8


def test_stream_inconsistent_settlement_is_rejected(monkeypatch):
    app = _start(monkeypatch, [dict(_sample(), loss=0.08)])
    app.slider[0].set_value(4).run()
    app.toggle[0].set_value(True).run()
    assert not app.exception and not app.success and "记录有误" in app.warning[0].value
