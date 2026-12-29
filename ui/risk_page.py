"""Compare archived streaming policies under matched simulated prices and failures."""
import csv
from math import isfinite

import streamlit as st

from src.agent_rl.stream.data import DATA
from src.agent_rl.stream.risk import CAPS


REPORTS = DATA / "risk"
SPLITS = {"夏季（跨季节）": "summer", "冬季（同季）": "winter", "太平洋（跨海域）": "pacific"}
TASKS = {"低速记录": "slow", "报告稀疏": "sparse"}
SCENARIOS = {"常规": "nominal", "服务退化": "outage", "高风险": "high_risk"}
POLICIES = {
    "risk_voi": "风险敏感 RL ＋ 信息价值",
    "risk_sl": "风险约束监督学习",
    "rl": "原始 RL",
    "risk_rl": "风险敏感 RL",
    "voi": "RL ＋ 信息价值",
    "adaptive_sl": "自适应监督学习",
    "one_step": "一步近邻重规划",
    "fixed": "固定时刻",
}


def _panel(name, split, task, scenario):
    result = {}
    with (REPORTS / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (row["split"], row["task"], row["scenario"]) != (split, task, scenario):
                continue
            if name != "summary" and row["policy"] != "risk_voi":
                continue
            key = row["policy"] if name == "summary" else row["baseline"]
            if key in result:
                raise ValueError("Duplicate comparison")
            result[key] = row
    return result


def _number(value):
    result = float(value)
    if not isfinite(result):
        raise ValueError("Invalid metric")
    return result


def _rate(value):
    return f"{_number(value):.2%}" if value != "" else "—"


def _comparison(split, task, scenario, baseline):
    panel = _panel("summary", split, task, scenario)
    pair = _panel("paired", split, task, scenario)[baseline]
    stability = _panel("stability", split, task, scenario)[baseline]
    for row in [*panel.values(), stability]:
        if any(row[field] != pair[field] for field in ("cases", "positives", "seeds", "tapes")):
            raise ValueError("Mismatched evaluation panels")
    delta = _number(pair["delta_loss"])
    low, high = _number(pair["loss_lo"]), _number(pair["loss_hi"])
    runs = int(stability["runs"])
    wins = int(stability["joint_wins"]) if int(pair["positives"]) else None
    difference = _number(panel[baseline]["loss"]) - _number(panel["risk_voi"]["loss"])
    if (abs(delta - difference) > 2e-6 or low > high or runs != int(pair["seeds"]) * int(pair["tapes"])
            or runs <= 0 or (wins is not None and not 0 <= wins <= runs)):
        raise ValueError("Inconsistent results")
    table = []
    for policy in dict.fromkeys(["risk_voi", baseline, *POLICIES]):
        row = panel[policy]
        calls, waste = _number(row["queries"]), _number(row["waste"])
        if not 0 <= waste <= calls <= 2:
            raise ValueError("Invalid query counts")
        table.append({"策略": POLICIES[policy], "平均损失": f"{_number(row['loss']):.4f}",
                      "漏报率": _rate(row["fnr"]), "误报率": _rate(row["fpr"]),
                      "平均查询次数": f"{calls:.3f}", "平均无收益次数": f"{waste:.3f}",
                      "无收益查询占比": f"{waste / calls:.2%}" if calls else "—"})
    return table, pair, delta, low, high, wins, runs


def render_risk():
    st.markdown("#### 学习信息价值，能否同时降低损失、漏报率和无收益查询次数？")
    st.caption("离线 AIS 回放。策略共用相同的历史记录、模拟成本和故障序列。预测目标描述收到的报告，不能据此判定真实险情。")
    a, b, c, d = st.columns([3, 2, 2, 3])
    split = SPLITS[a.selectbox("留出组", list(SPLITS), key="risk_split")]
    task = TASKS[b.selectbox("预测任务", list(TASKS), key="risk_task")]
    scenario = SCENARIOS[c.selectbox("情景", list(SCENARIOS), key="risk_scenario")]
    choices = {v: k for k, v in POLICIES.items() if k != "risk_voi"}
    baseline = choices[d.selectbox("对照策略", list(choices), key="risk_baseline")]
    try:
        table, pair, delta, low, high, wins, runs = _comparison(split, task, scenario, baseline)
    except (OSError, csv.Error, ValueError, TypeError, KeyError):
        st.warning("所选对照的报告不完整或不一致，请检查 docs/stream/risk 下的三个 CSV 文件。")
        return
    st.markdown(f"**{POLICIES['risk_voi']}** 与 **{POLICIES[baseline]}** 对比")
    st.caption(f"{pair['cases']} 个标识，其中 {pair['positives']} 个阳性。损失差为对照减去组合策略，正值表示组合策略损失更低。")
    left, middle, right = st.columns([2, 3, 2])
    left.metric("平均损失差", f"{delta:+.4f}")
    middle.markdown(f"配对 95% 置信区间\n\n**[{low:+.4f}, {high:+.4f}]**")
    right.metric("三项同时改善", "—" if wins is None else f"{wins} / {runs} 轮")
    st.caption(f"每轮按同一训练种子和故障序列比较。只有损失、漏报率、无收益查询次数均更低才算同时改善。"
               f"{pair['seeds']} 个种子 × {pair['tapes']} 条故障序列复用同一批标识。")
    st.dataframe(table, hide_index=True, width="stretch")
    fnr, fpr = CAPS[task]
    st.caption(f"风险策略仅在验证集选参时以漏报率 ≤ {fnr:.0%}、误报率 ≤ {fpr:.0%} 为目标，不能保证留出组达标。"
               "次数按窗口平均，占比以实际查询次数为分母。若跳过某次查询并重新决策后的损失不高于原损失，"
               "事后将该次查询计为无收益。")
