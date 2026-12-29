"""Compare archived action-conditioned scheduling policies and operating limits."""
import csv
from pathlib import Path

import streamlit as st

from ui.concurrent_page import PROFILES, TASKS, _number, _rate


REPORTS = Path(__file__).resolve().parents[1] / "docs" / "world"
DAYS = ("2026-02-08", "2026-03-24", "2026-04-07", "2026-05-09", "2026-06-11")
POLICIES = {
    "world_crl": "动作条件世界模型 + 约束 RL",
    "exogenous": "约束 RL · 忽略动作对负荷的影响",
    "myopic": "约束 RL · 只看当前收益",
    "world": "动作条件世界模型 · 不加新约束",
    "residual": "上轮跨船残差 RL",
    "risk_voi": "单船信息价值 RL",
    "risk_sl": "风险监督 · 先到先服务",
    "priority_sl": "风险监督 · 风险优先",
}
CAPS = ("fpr_cap", "delay_cap", "query_cap")


def _rows(name, day, task, profile):
    result = {}
    with (REPORTS / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (row["day"], row["task"], row["profile"]) != (day, task, profile):
                continue
            key = row["policy"] if name == "summary" else row["baseline"]
            if key in result or (name == "paired" and row["policy"] != "world_crl"):
                raise ValueError("Invalid world model comparison")
            result[key] = row
    return result


def _comparison(day, task, profile, baseline):
    panel = _rows("summary", day, task, profile)
    pair = _rows("paired", day, task, profile)[baseline]
    focal = panel["world_crl"]
    runs = int(pair["runs"])
    if (runs <= 0 or runs != int(focal["seeds"]) * int(focal["tapes"])
            or not 0 < int(focal["zones"]) <= int(focal["cases"])
            or not 0 <= int(focal["positives"]) <= int(focal["cases"])
            or not 0 <= int(pair["ties"]) <= runs - int(pair["loss_wins"])):
        raise ValueError("Invalid comparison counts")
    for key in ("loss", "fnr"):
        delta = _number(panel[baseline][key]) - _number(focal[key])
        if (abs(delta - _number(pair["delta_" + key])) > 2e-6
                or _number(pair[key + "_lo"]) > _number(pair[key + "_hi"])
                or not 0 <= int(pair[key + "_wins"]) <= runs):
            raise ValueError("Inconsistent paired results")
    limited = profile != "open"
    if limited and not 0 <= int(pair["joint_wins"]) <= min(
            int(pair["loss_wins"]), int(pair["fnr_wins"]), int(focal["feasible_runs"])):
        raise ValueError("Inconsistent joint wins")
    table = []
    for policy in dict.fromkeys(["world_crl", baseline, *POLICIES]):
        row = panel[policy]
        if any(row[k] != focal[k] for k in ("zones", "cases", "positives", "seeds", "tapes", *CAPS)):
            raise ValueError("Unmatched operating conditions")
        cost = _number(row["query_cost"])
        queries = _number(row["queries"])
        if abs(cost - 0.03 * queries) > 2e-6:
            raise ValueError("Inconsistent per-vessel query cost")
        entry = {"策略": POLICIES[policy], "平均损失": f"{_number(row['loss']):.4f}",
                 "漏报率": _rate(row["fnr"]), "误报率": _rate(row["fpr"]),
                 "平均延迟（分钟）": f"{_number(row['delay_minutes']):.2f}",
                 "每船查询成本": f"{cost:.5f}", "每船查询次数": f"{queries:.3f}",
                 "每船失败次数": f"{_number(row['failures']):.3f}"}
        if limited:
            for cap in CAPS:
                if _number(row[cap]) < 0:
                    raise ValueError("Negative operating limit")
            count = int(row["feasible_runs"])
            if not 0 <= count <= runs or row["feasible"] not in ("0", "1"):
                raise ValueError("Invalid feasibility record")
            entry.update({"均值达标": "是" if row["feasible"] == "1" else "否",
                          "达标轮数": f"{count} / {runs}"})
        table.append(entry)
    return table, focal, pair


def _across_days(task, profile, baseline):
    """Keep each date separate. A good mean cannot mask a failed day."""
    rows = []
    for day in DAYS:
        _, focal, pair = _comparison(day, task, profile, baseline)
        both = min(float(pair["loss_lo"]), float(pair["fnr_lo"])) > 0
        passed = both and int(pair["joint_wins"]) == int(pair["runs"])
        excess = [label for key, cap, label in zip(("fpr", "delay_minutes", "queries"), CAPS,
                                                   ("误报", "延迟", "查询"))
                  if float(focal[key]) > float(focal[cap])]
        status = "达标" if focal["feasible"] == "1" else "、".join(excess) or "超限"
        rows.append({"日期（UTC）": day, "损失差": f"{float(pair['delta_loss']):+.5f}",
                     "漏报率差（百分点）": f"{100 * float(pair['delta_fnr']):+.3f}",
                     "均值约束": status, "两项区间下界均为正": "是" if both else "否",
                     "联合获胜": f"{pair['joint_wins']} / {pair['runs']}",
                     "通过": "是" if passed else "否"})
    return rows


def render_world():
    st.markdown("#### 预测当前动作如何影响后续负荷，能否在约束内减少漏报？")
    st.caption("按历史 AIS 时间戳回放。每个地理格网共用模拟查询额度，查询故障也由模拟器生成。")
    a, b, c, d = st.columns([2, 2, 3, 4])
    day = a.selectbox("盲测日期（UTC）", DAYS, key="world_day")
    task = TASKS[b.selectbox("预测任务", list(TASKS), key="world_task")]
    profile = PROFILES[c.selectbox("格网共享额度", list(PROFILES), key="world_profile")]
    choices = {v: k for k, v in POLICIES.items() if k != "world_crl"}
    baseline = choices[d.selectbox("对照策略", list(choices), key="world_baseline")]
    try:
        table, focal, pair = _comparison(day, task, profile, baseline)
    except (OSError, csv.Error, ValueError, TypeError, KeyError):
        st.warning("该组结果缺失或不匹配，请检查 docs/world 下的汇总表和配对表。")
        return
    st.markdown(f"**{POLICIES['world_crl']}** 与 **{POLICIES[baseline]}** 对比")
    st.caption(f"{focal['zones']} 个格网共 {focal['cases']} 艘船，正例 {focal['positives']} 艘。"
               "两项差值均为对照减去本策略，正值表示本策略的损失或漏报率更低。")
    loss, fnr, joint = st.columns(3)
    loss.metric("平均损失差", f"{float(pair['delta_loss']):+.4f}")
    loss.caption(f"95% 区间 [{float(pair['loss_lo']):+.4f}, {float(pair['loss_hi']):+.4f}]")
    fnr.metric("漏报率差（百分点）", f"{100 * float(pair['delta_fnr']):+.2f}")
    fnr.caption(f"95% 区间 [{100 * float(pair['fnr_lo']):+.2f}, {100 * float(pair['fnr_hi']):+.2f}]")
    if profile == "open":
        joint.info("不限额用于检查保护逻辑兼容性，不评估三项约束。")
    else:
        joint.metric("联合获胜轮数", f"{pair['joint_wins']} / {pair['runs']}")
        joint.caption("同一轮损失和漏报率均低于对照，且本策略满足三项约束。")
    st.caption(f"{focal['seeds']} 个训练种子 × {focal['tapes']} 条故障序列。"
               f"其中损失更低 {pair['loss_wins']} 轮，漏报率更低 {pair['fnr_wins']} 轮。95% 区间按格网配对重采样。")
    if profile != "open":
        status = "达标" if focal["feasible"] == "1" else "未达标"
        st.markdown(f"#### 本策略的三项约束 · 均值{status}")
        limits = (("误报率", "fpr_cap", ".2%"), ("平均延迟（分钟）", "delay_cap", ".2f"),
                  ("每船查询次数", "query_cap", ".3f"))
        st.dataframe([{"指标": name, "实测均值": table[0][name], "上限": format(float(focal[key]), fmt)}
                      for name, key, fmt in limits],
                     hide_index=True, width="stretch")
        st.caption(f"每船平均查询成本为 {table[0]['每船查询成本']}，按次数上限折算为 {0.03 * float(focal['query_cap']):.5f}。"
                   f"逐轮检查时，{focal['feasible_runs']} / {pair['runs']} 轮同时满足三项约束。")
    st.markdown("#### 全部策略")
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("每船平均查询成本等于每船平均查询次数乘以 0.03。")
    if profile != "open":
        try:
            dates = _across_days(task, profile, baseline)
        except (OSError, csv.Error, ValueError, TypeError, KeyError):
            st.warning("跨日记录不全，无法核对稳定性。")
            return
        passed = sum(row["通过"] == "是" for row in dates)
        st.markdown(f"#### 同任务、同额度下，{passed} / {len(dates)} 天通过稳定性检验")
        st.caption("当天两项区间下界均为正，且每轮均联合获胜才通过。均值超限时列出对应指标。"
                   "此处仅比较所选对照，完整结论还需核对两类任务、两档额度和全部主对照。")
        st.dataframe(dates, hide_index=True, width="stretch")
