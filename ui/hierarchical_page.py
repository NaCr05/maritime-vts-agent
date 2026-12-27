"""Replay the visible prefix of an archived NOAA investigation, without training."""
import json

import streamlit as st

from src.agent_rl.hierarchical.data import DATA, load
from src.agent_rl.hierarchical.manager import Option, TARGETS, options
from src.agent_rl.hybrid.horizon import WIDTH, joint
from src.agent_rl.hybrid.long import evidence
from src.agent_rl.hybrid.routing import UNIT
from ui.hybrid_page import KINDS, _bounds, _decision, _timeline


EXAMPLES = DATA / "examples.json"
POLICIES = {"hrl": "分层强化学习", "manager_sl": "高层监督学习"}
SPLITS = {"winter": "冬季", "summer": "夏季", "pacific": "太平洋", "historical": "历史", "validation": "验证"}
TARGET_NAMES = {"joint": "联合核查", **{k: KINDS[k][0] for k in TARGETS}}


def _label(row):
    return (f"{SPLITS[row['split']]}样例 {row['vessel']} · {POLICIES[row['policy']]} · "
            f"预算 {row['budget']} · 种子 {row['seed']} · 故障序列 {row['tape']}（{row['failure']:.0%}）")


def _prefix(row, cursor):
    pair = next(p for p in load()[row["split"]] if str(p[0].vessels[0]) == row["vessel"])
    audit = joint(*pair, seed=row["tape"], failure=row["failure"])
    state = audit.start(row["budget"])
    visible, rounds = [], []
    for number, (target, cap, indices) in enumerate(row["route"], 1):
        if len(visible) == cursor:
            break
        if Option(target, cap) not in options(state) or not indices:
            raise ValueError("Invalid delegation")
        label = f"第 {number} 轮 · {TARGET_NAMES[target]}"
        left = cap
        for index in indices[:cursor - len(visible)]:
            after = audit.step(state, index)
            left -= state.remaining - after.remaining
            if left < 0 or target != "joint" and TARGETS[index // WIDTH] != target:
                raise ValueError("Out of scope")
            visible.append(evidence(state, index, after, label))
            state = after
        rounds.append(f"{label}　上限 {cap}，已用 {cap - left}，未用 {left}")
    if len(visible) != cursor:
        raise ValueError("Missing calls")
    if cursor == row["calls"] and (state.calls or state.proof != row["decision"]
                                   or (state.proof is not None) != row["certified"]
                                   or sum(len(r[2]) for r in row["route"]) != cursor
                                   or row["budget"] - state.remaining != row["credits"]):
        raise ValueError("Inconsistent recorded outcome")
    return state, visible, rounds


def render_hierarchical():
    st.markdown("#### 异常与航次是否各自至少命中两段？")
    st.caption("使用 NOAA 轨迹生成的匿名样例。每项按记录顺序分为六段。高层策略选择核查目标和本轮预算上限，未用额度可留给后续轮次。")
    st.caption(" ".join(KINDS[k][1] for k in TARGETS))
    try:
        rows = json.loads(EXAMPLES.read_text(encoding="utf-8"))
        labels = [_label(row) for row in rows]
        if not labels:
            raise ValueError("No examples")
    except (OSError, ValueError, TypeError, KeyError):
        st.info("暂无可回放的 NOAA 样例。请检查 docs/hierarchical/examples.json。")
        return
    chosen = st.selectbox("样例与高层策略", labels, key="noaa_case")
    index = labels.index(chosen)
    row = rows[index]
    st.caption(f"对齐工具的模拟失败率为 {row['failure']:.0%}，失败仍计费，可再调用备用工具。")
    cursor = st.slider("回放至第几次调用", 0, row["calls"], 0, key=f"noaa_step_{index}")
    try:
        state, visible, rounds = _prefix(row, cursor)
    except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration):
        st.warning("样例与本地 NOAA 证据不一致，无法继续回放。")
        return
    spent = row["budget"] - state.remaining
    st.caption(f"{_bounds(TARGETS, visible)}　·　累计消耗 {spent}　·　剩余预算 {state.remaining} / {row['budget']}")
    if rounds:
        st.markdown("  \n".join(rounds))
    if cursor == row["calls"]:
        show = st.success if state.proof else st.info
        reward = float(state.proof is not None) - UNIT * spent
        show(f"{_decision(state.proof or 'abstain')}　·　回报 {reward:.2f}")
    _timeline(TARGETS, visible)
