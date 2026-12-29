"""Inspect matched concurrent AIS replays without running the simulator."""
import csv
from math import isfinite
from pathlib import Path

import streamlit as st


REPORTS = Path(__file__).resolve().parents[1] / "docs" / "concurrent"
DAYS = ("2026-03-11", "2026-04-18", "2026-05-21", "2026-06-30")
TASKS = {"低速记录": "slow", "报告稀疏": "sparse"}
PROFILES = {"紧张 · 1 次，每 60 分钟补 1 次": "tight",
            "中等 · 2 次，每 30 分钟补 1 次": "medium", "不限额": "open"}
POLICIES = {
    "residual": "跨船残差 RL",
    "local": "只看当前收益的残差 RL",
    "veto": "仅在监督策略请求时查询",
    "risk_sl": "风险监督 · 先到先服务",
    "priority_sl": "风险监督 · 风险优先",
    "risk_voi": "单船信息价值 RL",
}


def _rows(name, day, task, profile):
    panel = {}
    with (REPORTS / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (row["day"], row["task"], row["profile"]) != (day, task, profile):
                continue
            key = row["policy"] if name == "summary" else row["baseline"]
            if key in panel or (name == "paired" and row["policy"] != "residual"):
                raise ValueError("Invalid concurrent comparison")
            panel[key] = row
    return panel


def _number(value):
    number = float(value)
    if not isfinite(number):
        raise ValueError("Invalid metric")
    return number


def _rate(value):
    if value == "":
        return "—"
    number = _number(value)
    if not 0 <= number <= 1:
        raise ValueError("Invalid rate")
    return f"{number:.2%}"


def _comparison(day, task, profile, baseline):
    panel = _rows("summary", day, task, profile)
    pair = _rows("paired", day, task, profile)[baseline]
    focal = panel["residual"]
    runs, wins, ties = (int(pair[k]) for k in ("runs", "loss_wins", "ties"))
    delta, lo, hi = (_number(pair[k]) for k in ("delta_loss", "loss_lo", "loss_hi"))
    difference = _number(panel[baseline]["loss"]) - _number(focal["loss"])
    if (abs(delta - difference) > 2e-6 or lo > hi or min(wins, ties) < 0 or wins + ties > runs
            or runs <= 0 or runs != int(focal["seeds"]) * int(focal["tapes"])
            or not 0 < int(focal["zones"]) <= int(focal["cases"])
            or not 0 <= int(focal["positives"]) <= int(focal["cases"])):
        raise ValueError("Mismatched concurrent results")
    table = []
    for policy in dict.fromkeys(["residual", baseline, *POLICIES]):
        row = panel[policy]
        if any(row[k] != focal[k] for k in ("zones", "cases", "positives", "seeds", "tapes")):
            raise ValueError("Unmatched concurrent panel")
        table.append({"策略": POLICIES[policy], "平均损失": f"{_number(row['loss']):.4f}",
                      "漏报率": _rate(row["fnr"]), "误报率": _rate(row["fpr"]),
                      "每船查询": f"{_number(row['queries']):.3f}",
                      "平均延迟（分钟）": f"{_number(row['delay_minutes']):.1f}",
                      "并发比例": _rate(row["concurrent"]), "截止前首查": _rate(row["early"]),
                      "提前或新增": _rate(row["proactive"]), "推迟": _rate(row["deferred"]),
                      "放弃": _rate(row["skipped"]), "每船未获准": f"{_number(row['denied']):.3f}",
                      "每船查询失败": f"{_number(row['failures']):.3f}"})
    return table, focal, delta, lo, hi, wins, ties, runs


def _schedule(day, task, profile):
    """Show one pair of token ledgers from the same arrivals and failure tape."""
    with (REPORTS / "timeline.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r["day"], r["task"], r["profile"]) == (day, task, profile)]
    if not rows:
        return None, []
    first = rows[0]
    capacity, period = {"tight": (1, 6), "medium": (2, 3)}[profile]
    balances = {}
    table = []
    for offset, row in enumerate(rows):
        t = int(row["utc"])
        if (int(first["utc"]) % period or t != int(first["utc"]) + offset or offset >= period
                or any(row[k] != first[k] for k in ("seed", "tape", "zone"))):
            raise ValueError("Unpaired schedule")
        slot = {"UTC": f"{t // 6:02}:{(t % 6) * 10:02}"}
        for name, title in (("local", "当前收益"), ("residual", "跨船规划")):
            left = int(row[name + "_before"])
            active = int(row[name + "_active"])
            queries = row[name + "_ships"].split()
            if (not len(queries) <= left <= capacity or active < len(queries)
                    or balances.get(name, left) != left):
                raise ValueError("Invalid token balance")
            balances[name] = left - len(queries)
            slot[title + " · 活跃数"] = active
            slot[title + " · 额度"] = f"{left} → {balances[name]}"
            slot[title + " · 查询船号"] = "、".join(queries) or "—"
        table.append(slot)
    return first, table


def render_concurrent():
    st.markdown("#### 多船同时活跃时，该把查询额度留给谁？")
    st.caption("按历史 AIS 时间戳回放。同一 4° × 4° 地理格网内的船共享查询额度。额度上限、补充速度和故障均由模拟器设定。")
    a, b, c, d = st.columns([2, 2, 3, 3])
    day = a.selectbox("盲测日期（UTC）", DAYS, key="concurrent_day")
    task = TASKS[b.selectbox("预测任务", list(TASKS), key="concurrent_task")]
    profile = PROFILES[c.selectbox("格网共享额度", list(PROFILES), key="concurrent_profile")]
    choices = {v: k for k, v in POLICIES.items() if k != "residual"}
    baseline = choices[d.selectbox("对照策略", list(choices), key="concurrent_baseline")]
    try:
        table, focal, delta, lo, hi, wins, ties, runs = _comparison(day, task, profile, baseline)
    except (OSError, csv.Error, ValueError, TypeError, KeyError):
        st.warning("该组结果缺失或不匹配，请检查 docs/concurrent 下的汇总表和配对表。")
        return
    if profile == "open":
        st.info("不限额时，跨船残差 RL 按设计沿用先到先服务的风险监督策略。")
    elif baseline == "local":
        st.caption("两种残差策略都能主动查询、等待或放弃。跨船策略还会评估当前用掉一次额度对其他船的影响。")
    st.markdown(f"**跨船残差 RL** 与 **{POLICIES[baseline]}** 对比")
    st.caption(f"{focal['zones']} 个格网，共 {focal['cases']} 艘船，其中正例 {focal['positives']} 艘。"
               "损失差为对照减去跨船残差 RL，正值表示跨船策略损失更低。")
    left, center, right = st.columns([2, 3, 3])
    left.metric("平均损失差", f"{delta:+.4f}")
    center.markdown(f"按格网配对的 95% 区间\n\n**[{lo:+.4f}, {hi:+.4f}]**")
    right.metric(f"胜 / 平 / 负（共 {runs} 轮）", f"{wins} / {ties} / {runs - wins - ties}")
    st.caption(f"{focal['seeds']} 个训练种子 × {focal['tapes']} 条故障序列共用同一批船。"
               "区间按当日完整格网配对重采样，以船数加权。")
    quality = ("策略", "平均损失", "漏报率", "误报率", "每船查询", "平均延迟（分钟）", "并发比例")
    st.dataframe([{k: row[k] for k in quality} for row in table], hide_index=True, width="stretch")
    st.markdown("#### 查询时机和资源使用")
    timing = ("策略", "截止前首查", "提前或新增", "推迟", "放弃", "每船未获准", "每船查询失败")
    st.dataframe([{k: row[k] for k in timing} for row in table], hide_index=True, width="stretch")
    st.caption("并发比例表示活跃船数峰值至少为 2 的比例。截止前首查指首次查询早于截止时刻。"
               "提前或新增、推迟和放弃均相对先到先服务的风险监督策略计算。未获准和查询失败按每船次数统计。")
    st.caption("稳定优势要求在紧张和中等额度下，每个日期和任务对两种监督策略、只看当前收益的残差 RL 的损失差区间下界均大于零，且 15 轮全胜。")
    if baseline == "local" and profile != "open" and (REPORTS / "timeline.csv").is_file():
        try:
            example, ledger = _schedule(day, task, profile)
        except (OSError, csv.Error, ValueError, TypeError, KeyError):
            st.warning("回放明细异常，请检查 timeline.csv。")
            return
        if example:
            st.markdown("#### 同一笔额度在什么时间用掉？")
            st.caption(f"格网 {example['zone']}，训练种子 {example['seed']}，故障序列 {example['tape']}。"
                       "展示同一补充周期内，跨船策略把查询留给另一艘船的首个匹配例子。"
                       "箭头两侧为查询前后的额度，船号为当日匿名序号。选例不依据结果好坏。")
            st.dataframe(ledger, hide_index=True, width="stretch")
        else:
            st.caption("该组未找到同一补充周期内将查询移给后船的匹配例子。")
