"""Reveal one archived AIS observation at a time, then settle the forecast."""
import json

import streamlit as st

from src.agent_rl.stream.data import DATA
from src.agent_rl.stream.env import BUDGET, DEADLINE, SCENARIOS, terminal_cost


EXAMPLES = DATA / "examples.json"
PRICES = SCENARIOS["nominal"]
MAX_ACTIONS = DEADLINE + BUDGET + 1
TASKS = {
    "slow": ("低速记录", "是否有至少 5 分钟记录到低于 1 节的航速？"),
    "sparse": ("报告稀疏", "收到 AIS 报告的分钟数是否少于 5？"),
}
SPLITS = {"winter": "冬季", "summer": "夏季", "pacific": "太平洋"}
BULLETINS = {"silent": "无报告", "below3": "均低于 3 节", "moving": "有记录达到 3 节或以上"}
SPEEDS = ("低于 1 节", "1 至不足 2 节", "2 至不足 3 节", "3 至不足 8 节", "至少 8 节")
ACTIONS = {"wait": "等待 10 分钟", "query": "查询明细", "alert": "预警并结束", "clear": "不预警并结束"}


def _label(row):
    if row["scenario"] != "nominal" or row["policy"] != "rl" or not 1 <= len(row["steps"]) <= MAX_ACTIONS:
        raise ValueError("Expected a nominal RL trajectory")
    return (f"{TASKS[row['task']][0]} · {SPLITS[row['split']]}样例 {row['case_id']} · "
            f"种子 {row['seed']} · 故障序列 {row['tape']}")


def _detail(data):
    if data is None:
        return "—"
    if data == "failed":
        return "查询失败，已扣费"
    if not data["reports"]:
        return "整段未收到报告"
    return (f"有报告 {data['reports']} 分钟，其中低速 {data['low']} 分钟。"
            f"末次航速{SPEEDS[data['last']]}，距今 {data['silence']} 分钟")


def _history(steps, cursor):
    # The next observation is visible after the previous action. Its own
    # action and fee stay hidden until the slider advances again.
    rows = ["| 时刻 | 近 10 分钟简报 | 已付费明细 | 动作 | 费用 |", "|---|---|---|---|---:|"]
    for i, step in enumerate(steps[:cursor + 1]):
        minute = (step["tick"] + 1) * 10
        action = ACTIONS[step["action"]] if i < cursor else "待决策"
        fee = f"{step['cost']:.2f}" if i < cursor else "—"
        rows.append(f"| {minute} 分 | {BULLETINS[step['bulletin']]} | {_detail(step['detail'])} | {action} | {fee} |")
    return "\n".join(rows)


def _settle(row, spent):
    stop = row["steps"][-1]
    alert = stop["action"] == "alert"
    target = row["slow_minutes"] >= 5 if row["task"] == "slow" else row["report_minutes"] < 5
    fee = terminal_cost(PRICES, stop["tick"], target, alert) / 1000
    delay = PRICES.delay * stop["tick"] / 1000 if target else 0
    if row["target"] != target or abs(spent + fee - row["loss"]) > 1e-8:
        raise ValueError("Inconsistent settlement")
    show = st.success if alert == target else st.warning
    verdict = "判断正确" if alert == target else ("误报" if alert else "漏报")
    show(f"第 80 分钟结算 · {verdict}　｜　总损失 {row['loss']:.2f}　｜　累计回报 {0 - row['loss']:.2f}")
    st.caption(f"目标时段有报告 {row['report_minutes']} 分钟，其中低速 {row['slow_minutes']} 分钟。"
               f"行动费用 {spent:.2f}，误判成本 {fee - delay:.2f}，延迟成本 {delay:.2f}。")


def render_stream():
    st.markdown("#### 现在结束，还是等下一份 AIS 简报？")
    st.caption("强化学习策略离线回放。第 10 分钟收到首次简报，最晚在第 60 分钟做出预测。"
               "每分钟只看最后一条有效报告，低速指航速低于 1 节。报告稀疏只反映数据接收情况。")
    try:
        rows = json.loads(EXAMPLES.read_text(encoding="utf-8"))
        labels = [_label(row) for row in rows]
        if not labels:
            raise ValueError("No examples")
    except (OSError, ValueError, TypeError, KeyError):
        st.info("暂无可回放的动态 AIS 样例。请检查 docs/stream/examples.json。")
        return
    index = labels.index(st.selectbox("预测任务与样例", labels, key="stream_case"))
    row = rows[index]
    st.markdown(f"**第 60 分钟起的 20 分钟内，{TASKS[row['task']][1]}**")
    st.caption(f"模拟费用按每等待 10 分钟 {PRICES.wait / 1000:.2f}、每次查询 {PRICES.query / 1000:.2f} 计算。"
               f"查询失败率 {PRICES.failure}%，失败照常扣费。误报损失 1，漏报损失 {PRICES.miss / 1000:g}。"
               f"若目标出现，每等待 10 分钟另计 {PRICES.delay / 1000:.2f}。")
    # A fixed range avoids giving away how early a policy will stop.
    cursor = st.slider("回放到第几步（最多等待 5 次、查询 2 次，提交预测后停止）",
                       0, MAX_ACTIONS, 0, key=f"stream_step_{index}")
    steps = row["steps"]
    done = steps[:cursor]
    try:
        spent = sum(step["cost"] for step in done)
        remaining = BUDGET - sum(step["action"] == "query" for step in done)
        st.markdown(_history(steps, cursor))
        st.caption(f"已执行 {len(done)} 步　·　剩余查询额度 {remaining} 次　·　累计行动费用 {spent:.2f}")
        if cursor >= len(steps):
            if steps[-1]["action"] not in ("alert", "clear"):
                raise ValueError("Incomplete forecast")
            if st.toggle("跳到第 80 分钟查看结算", key=f"stream_settle_{index}"):
                _settle(row, spent)
            else:
                st.info("预测已提交，后续简报停止。到第 80 分钟才能核对结果。")
    except (ValueError, TypeError, KeyError, IndexError):
        st.warning("样例的回放记录有误，请检查 docs/stream/examples.json。")
