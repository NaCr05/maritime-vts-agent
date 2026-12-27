"""Replay controls must expose only the visible prefix of a recorded episode."""
import json
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from ui import hybrid_page


def _start(monkeypatch, source):
    monkeypatch.setattr(hybrid_page, "EXAMPLES", source)
    app = AppTest.from_string("from ui.agent_rl_page import render_agent_rl_page\nrender_agent_rl_page(None)",
                              default_timeout=45)
    app.session_state["rl_environment"] = "Hybrid 长程决策"
    app.run()
    assert not app.exception and not app.error
    return app


def test_missing_replay_file(monkeypatch):
    source = Mock()
    source.read_text.side_effect = FileNotFoundError
    app = _start(monkeypatch, source)
    assert any("examples.json" in box.value for box in app.info)
    assert not app.slider and not app.selectbox


def test_hybrid_replay_hides_future_results_and_expert_transitions(monkeypatch):
    start = dict(expert="knn_replan", tool="scan", part=2, price=1, left=4, right=6,
                 hit=None, failed=False, remaining=7, bounds=[0, 6])
    failure = dict(start, expert="fitted_q", tool="join", price=2, failed=True, remaining=5)
    backup = dict(failure, tool="backup", hit=True, failed=False, remaining=3, bounds=[1, 6])
    final = dict(start, expert="fitted_q", part=5, left=14, right=11, hit=True, remaining=2, bounds=[2, 6])
    solved = dict(decision="yes", reward=0.88, credits=6, steps=[start, failure, backup, final])
    stopped = dict(decision="abstain", reward=-0.02, credits=1, steps=[start])
    case = dict(kind="voyage", goal="repeat", vessel=999, month="2019-06", budget=8,
                policies={"knn_replan": stopped, "hybrid": solved})
    scans = [dict(start, part=i, left=0, hit=False, remaining=8 - i, bounds=[0, 6 - i]) for i in range(1, 7)]
    count = dict(decision="0", reward=0.88, credits=6, steps=scans)
    counted = dict(case, kind="anomaly", goal="count", policies={"no_rl": count})
    source = Mock()
    source.read_text.return_value = json.dumps([case, counted])
    app = _start(monkeypatch, source)
    assert "0.88" in app.success[0].value
    assert "测试样例" in app.caption[0].value

    def body():
        return app.get("html")[0].proto.body

    assert "近邻重规划 → Fitted Q" in body() and "第 5 段 · 扫描" in body()
    app.slider[0].set_value(1).run()
    assert "长间隔 4" in body() and "Fitted Q" not in body() and not app.success
    assert "对齐失败" not in body() and "第 5 段 · 扫描" not in body()
    app.slider[0].set_value(2).run()
    assert "对齐失败" in body() and "消耗 2　剩余 5" in body() and "第 2 段 · 备用核查" not in body()
    app.slider[0].set_value(3).run()
    assert "第 2 段 · 备用核查" in body() and "第 5 段 · 扫描" not in body()
    app.slider[0].set_value(0).run()
    assert "长间隔 4" not in body() and "近邻重规划" not in body()
    assert "剩余预算 8 / 8" in app.caption[-1].value
    app.selectbox("hybrid_policy").select("近邻重规划").run()
    assert "证据不足" in app.info[0].value and not app.success
    app.selectbox("hybrid_case").select(app.selectbox("hybrid_case").options[1]).run()
    assert not app.exception and "异常点 0" in body() and "共 0 段命中" in app.success[0].value
    assert "共有几个分段命中" in app.markdown[0].value


def test_joint_separates_anomaly_and_voyage_proofs(monkeypatch):
    steps = [
        dict(expert="knn_replan", tool="scan", part=i, price=1, left=12 if i <= 2 else 0, right=10,
             hit=i <= 2, failed=False, remaining=9 - j, bounds=[min(j, 2), 12 - max(j - 2, 0)])
        for j, i in enumerate((1, 2, 7, 8, 9, 10, 11), 1)
    ]
    steps[-1]["blocks"] = [[2, 6], [0, 1]]
    trace = dict(decision="yes/no", reward=0.86, credits=7, steps=steps)
    case = dict(kind="joint", goal="joint", vessel=999, month="2019-06", budget=9, policies={"hybrid": trace})
    source = Mock()
    source.read_text.return_value = json.dumps([case])
    app = _start(monkeypatch, source)
    assert "异常命中至少两段，航次命中不足两段" in app.success[0].value
    assert "航次 0 至 1 段" in app.caption[-1].value
    app.slider[0].set_value(3).run()
    assert not app.success
    assert "异常 2 至 6 段" in app.caption[-1].value and "航次 0 至 5 段" in app.caption[-1].value
    body = app.get("html")[0].proto.body
    assert "航次判断 · 第 1 段 · 扫描" in body and "航次判断 · 第 2 段 · 扫描" not in body
