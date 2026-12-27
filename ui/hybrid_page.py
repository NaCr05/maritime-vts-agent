"""Read-only replay of published, held-out long-horizon trajectories."""
from html import escape
import json
from pathlib import Path

import streamlit as st


EXAMPLES = Path(__file__).resolve().parents[1] / "docs" / "hybrid" / "examples.json"
POLICIES = {
    "hybrid": "Hybrid Agent", "knn_replan": "近邻重规划", "supervised": "监督式排序",
    "fitted_q": "Fitted Q", "no_rl": "Hybrid（不含 RL）", "fixed": "固定计划",
    "cheap_first": "低成本优先", "q_learning": "表格 Q-learning",
}
TOOLS = {"scan": "扫描", "join": "对齐核查", "backup": "备用核查"}
KINDS = {
    "anomaly": ("异常核查", "同一条记录既是统计异常点，航速又达到 10 节。", "异常点", "至少 10 节"),
    "voyage": ("航次判断", "相邻记录间隔至少 30 分钟，且两端在同一航次内。", "长间隔", "航次内相邻点对"),
}
GOALS = {"repeat": "至少两段", "count": "命中段数", "joint": "双项核查", "staged": "分步双项核查"}
QUESTIONS = {
    "repeat": "是否至少有两个分段命中？",
    "count": "共有几个分段命中？",
    "joint": "共用一份预算，分别判断异常和航次是否至少命中两段。",
    "staged": "先查异常，再查航次。两项是否各自至少命中两段？",
}


def _label(example):
    task = GOALS[example["goal"]]
    if example["kind"] != "joint":
        task = KINDS[example["kind"]][0] + " · " + task
    return f"{task} · 船 {example['vessel']} · {example['month']} · 预算 {example['budget']}"


def _evidence(step, kind):
    if step["failed"]:
        return "failed", "待备用核查", "对齐失败，可用备用工具核查"
    if step["hit"] is None:
        status, result = "pending", "待核查"
    else:
        status, result = ("hit", "命中") if step["hit"] else ("miss", "排除")
    if step["tool"] == "scan":
        a, b = KINDS[kind][2:]
        return status, result, f"{a} {step['left']}，{b} {step['right']} · {result}"
    return status, result, result


def _timeline(kinds, visible):
    parts = [("unseen", "未查")] * (6 * len(kinds))
    rows = []
    previous = None
    for i, step in enumerate(visible, 1):
        index = step["part"] - 1
        kind = kinds[index // 6]
        prefix = KINDS[kind][0] + " · " if len(kinds) == 2 else ""
        status, label, evidence = _evidence(step, kind)
        parts[index] = status, label
        name = step["expert"]
        expert = POLICIES.get(name, name)
        if previous and previous != name:
            expert = f"{POLICIES.get(previous, previous)} → {expert}"
        previous = name
        rows.append(f"""
        <li><b>{i:02}</b>
          <div><strong>{prefix}第 {index % 6 + 1} 段 · {TOOLS[step['tool']]}</strong><small>{escape(expert)}</small></div>
          <div>{escape(evidence)}<small>消耗 {step['price']}　剩余 {step['remaining']}</small></div>
        </li>""")
    strips = []
    for j, kind in enumerate(kinds):
        group = parts[6 * j:6 * j + 6]
        heading = KINDS[kind][0] if len(kinds) == 2 else ""
        strip = "".join(f'<div class="{status}">第 {i} 段<strong>{label}</strong></div>'
                        for i, (status, label) in enumerate(group, 1))
        strips.append(f'{heading}<div class="parts">{strip}</div>')
    st.html(f"""
    <style>
    .ais-hybrid {{color:#0d3448;background:#f5fafc;border:1px solid #deecf1;border-radius:12px;
        padding:14px;font:14px/1.5 "PingFang SC","Microsoft YaHei",sans-serif}}
    .ais-hybrid .parts {{display:grid;grid-template-columns:repeat(6,1fr);gap:6px;margin:4px 0}}
    .ais-hybrid .parts div {{border-radius:5px;padding:8px 0;text-align:center;background:#e3edf2}}
    .ais-hybrid .parts strong {{display:block}}
    .ais-hybrid .parts .hit {{background:#116e69;color:white}}
    .ais-hybrid .parts .miss {{background:#cedfe7}}
    .ais-hybrid .parts .failed,.ais-hybrid .parts .pending {{background:#ffebd6;color:#873914}}
    .ais-hybrid ol {{list-style:none;padding:0;margin:0}}
    .ais-hybrid li {{display:grid;grid-template-columns:26px 2fr 3fr;gap:4px 10px;
        margin:12px 0 0;padding:12px 0 0;border-top:1px solid #deecf1}}
    .ais-hybrid b {{font:600 16px ui-monospace,monospace;color:#116e69}}
    .ais-hybrid small {{display:block;font-size:13px;color:#355869}}
    @media(max-width:720px){{
      .ais-hybrid .parts {{grid-template-columns:repeat(3,1fr)}}
      .ais-hybrid li {{grid-template-columns:24px 1fr}}
      .ais-hybrid li div:last-child {{grid-column:2}}
    }}
    </style>
    <section class="ais-hybrid" aria-label="各段证据与已执行的调用">
      {''.join(strips)}<ol>{''.join(rows)}</ol>
    </section>""")


def _bounds(kinds, visible):
    def interval(low, high):
        return f"{low} 段" if low == high else f"{low} 至 {high} 段"

    if len(kinds) == 1:
        return "命中范围　" + (interval(*visible[-1]["bounds"]) if visible else "0 至 6 段")
    blocks = visible[-1].get("blocks") if visible else None
    if not blocks:
        # Joint tasks have two separate thresholds. Never pool the counts.
        cells = [None] * 12
        for step in visible:
            cells[step["part"] - 1] = step["hit"]
        blocks = [(group.count(True), 6 - group.count(False)) for group in (cells[:6], cells[6:])]
    return f"异常 {interval(*blocks[0])}　 ·　航次 {interval(*blocks[1])}"


def _decision(value):
    if "/" in value:
        a, b = value.split("/")
        labels = {"yes": "至少两段", "no": "不足两段"}
        return f"异常命中{labels[a]}，航次命中{labels[b]}"
    verdict = {"yes": "是，至少两段命中", "no": "否，命中不足两段", "abstain": "证据不足，保留区间"}
    return verdict.get(value, f"共 {value} 段命中")


def render_hybrid():
    st.caption("这里回放仓库保存的留出测试样例。切换本地 CSV 不会改变样例，页面也不会训练模型。")
    try:
        examples = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        examples = None
    if not examples:
        st.info("暂无可回放的长程样例。请检查仓库中的 docs/hybrid/examples.json。")
        return

    left, right = st.columns([2, 1])
    labels = [_label(x) for x in examples]
    selected = left.selectbox("留出样例", labels, key="hybrid_case")
    idx = labels.index(selected)
    case = examples[idx]
    policies = case["policies"]
    names = {POLICIES.get(p, p): p for p in dict.fromkeys([*POLICIES, *policies]) if p in policies}
    policy = names[right.selectbox("查询策略", list(names), key="hybrid_policy")]
    trace = policies[policy]
    kinds = ("anomaly", "voyage") if case["kind"] == "joint" else (case["kind"],)
    st.markdown(f"#### {QUESTIONS[case['goal']]}")
    definitions = " ".join(KINDS[k][1] for k in kinds)
    st.caption("按时间将当月记录近似等量分为六段，每项在每段最多计一次命中。" + definitions)
    st.caption("扫描先返回两项计数，仍有歧义时需对齐核查。对齐工具的模拟失败率默认为 20%，失败后可调用备用工具。")
    if case["goal"] == "staged":
        st.caption("共用总预算，每项各自选择后续策略。局部预算 6 用尽或不足时，剩余查询优先选择便宜的工具。")
    steps = trace["steps"]
    cursor = st.slider("回放至第几次调用", 0, len(steps), len(steps),
                       key=f"hybrid_step_{idx}_{policy}") if steps else 0
    visible = steps[:cursor]
    remaining = visible[-1]["remaining"] if visible else case["budget"]
    st.caption(f"{_bounds(kinds, visible)}　 ·　剩余预算 {remaining} / {case['budget']}")
    if cursor == len(steps):
        decision = trace["decision"]
        show = st.info if decision == "abstain" else st.success
        show(f"{_decision(decision)}　·　消耗 {trace['credits']}　·　回报 {trace['reward']:.2f}")
    _timeline(kinds, visible)
