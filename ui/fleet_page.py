"""Compare archived decisions for queues of eight ships sharing one query budget."""
import csv
from math import isfinite
from pathlib import Path

import streamlit as st


REPORTS = Path(__file__).resolve().parents[1] / "docs" / "fleet"
DAYS = ("2026-06-23", "2026-06-26", "2026-06-29")
TASKS = {"低速记录": "slow", "报告稀疏": "sparse"}
BUDGETS = (2, 4, 16)
POLICIES = {
    "residual": "残差强化学习",
    "quota": "按进度分配的监督策略",
    "risk_sl": "风险约束监督策略",
    "risk_voi": "风险与信息价值 RL",
    "myopic": "只看当前收益",
    "fleet_q": "多船 Q 策略",
}


def _rows(name, day, task, budget):
    result = {}
    with (REPORTS / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (row["day"], row["task"], int(row["budget"])) != (day, task, budget):
                continue
            key = row["policy"] if name == "summary" else row["baseline"]
            if key in result or (name == "paired" and row["policy"] != "residual"):
                raise ValueError("Invalid fleet comparison")
            result[key] = row
    return result


def _number(value):
    number = float(value)
    if not isfinite(number):
        raise ValueError("Invalid fleet metric")
    return number


def _rate(value):
    if value == "":
        return "—"
    number = _number(value)
    if not 0 <= number <= 1:
        raise ValueError("Invalid fleet rate")
    return f"{number:.2%}"


def _comparison(day, task, budget, baseline):
    panel = _rows("summary", day, task, budget)
    pair = _rows("paired", day, task, budget)[baseline]
    focal = panel["residual"]
    runs, wins, ties = (int(pair[k]) for k in ("runs", "loss_wins", "ties"))
    delta, lo, hi = (_number(pair[k]) for k in ("delta_loss", "loss_lo", "loss_hi"))
    difference = _number(panel[baseline]["loss"]) - _number(focal["loss"])
    if (abs(delta - difference) > 2e-6 or lo > hi or min(wins, ties) < 0 or wins + ties > runs
            or runs <= 0 or runs != int(focal["seeds"]) * int(focal["tapes"])
            or int(focal["cases"]) != 8 * int(focal["fleets"])):
        raise ValueError("Mismatched fleet results")
    table = []
    for policy in dict.fromkeys(["residual", baseline, *POLICIES]):
        row = panel[policy]
        if any(row[k] != focal[k] for k in ("cases", "fleets", "positives", "seeds", "tapes")):
            raise ValueError("Unmatched fleet panel")
        table.append({"策略": POLICIES[policy], "平均损失": f"{_number(row['loss']):.4f}",
                      "漏报率": _rate(row["fnr"]), "误报率": _rate(row["fpr"]),
                      "每船查询": f"{_number(row['queries']):.3f}",
                      "到达时无额度": _rate(row["empty"]),
                      "前四艘损失": f"{_number(row['first_loss']):.4f}",
                      "后四艘损失": f"{_number(row['last_loss']):.4f}"})
    return table, focal, delta, lo, hi, wins, ties, runs


def render_fleet():
    st.markdown("#### 多船共享预算下，何时该为后面的船保留查询额度？")
    st.caption("用新日期的历史 AIS 记录模拟排队，顺序由实验构造。每组 8 艘船依次共享一份预算，"
               "一次查询用掉一个额度，失败也扣费。费用与故障由模拟器设定。")
    a, b, c, d = st.columns([2, 2, 2, 3])
    day = a.selectbox("盲测日期", DAYS, key="fleet_day")
    task = TASKS[b.selectbox("预测任务", list(TASKS), key="fleet_task")]
    budget = c.selectbox("每组查询额度", BUDGETS, key="fleet_budget")
    choices = {v: k for k, v in POLICIES.items() if k != "residual"}
    baseline = choices[d.selectbox("对照策略", list(choices), key="fleet_baseline")]
    try:
        table, focal, delta, lo, hi, wins, ties, runs = _comparison(day, task, budget, baseline)
    except (OSError, csv.Error, ValueError, TypeError, KeyError):
        st.warning("该组结果缺失或不匹配，请检查 docs/fleet 下的汇总表和配对表。")
        return
    if budget == 16:
        st.info("每船最多查询两次，16 个额度足够全部 8 艘船使用。此时残差策略按设计沿用风险约束监督策略。")
    st.markdown(f"**残差强化学习** 与 **{POLICIES[baseline]}** 对比")
    st.caption(f"{focal['fleets']} 组共 {focal['cases']} 艘船。损失差为对照减去残差策略，正值表示残差策略损失更低。")
    left, center, right = st.columns([2, 3, 3])
    left.metric("平均损失差", f"{delta:+.4f}")
    center.markdown(f"按船组配对的 95% 区间\n\n**[{lo:+.4f}, {hi:+.4f}]**")
    right.metric(f"胜 / 平 / 负（共 {runs} 轮）", f"{wins} / {ties} / {runs - wins - ties}")
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(f"每轮使用同一训练种子和故障序列做对照。{focal['seeds']} 个种子 × {focal['tapes']} 条故障序列复用同一批船组。"
               "损失按船取平均。“到达时无额度”表示接到该船任务时共享额度已用完的比例。")
    st.caption("稳定优势要求在预算 2 和 4 下，每个日期、每项任务对两种监督策略都满足区间下界大于零，"
               "且 15 轮全部获胜。单组领先只代表该组的结果。")
