"""Bind questions to local tool results before releasing an AIS data answer."""
from itertools import product
import re

from src.agent_contract import month_mentions
from src.vector_store import vessel_mentions


_MATRIX = re.compile(
    r"(?:每艘|各船|两艘).*?(?:每个?月|各月|两个月)|所有组合|交叉|"
    r"(?:每个?月|各月).*?(?:每艘|各船)|(?:each|both|every) (?:ship|vessel)s?.*?(?:each|both|every) month|"
    r"(?:each|both|every) month.*?(?:each|both|every) (?:ship|vessel)", re.I
)
_PAIRED = re.compile(r"分别在|依次在|一一对应|respectively", re.I)
_UNSUPPORTED_SCOPE = re.compile(
    r"\d{4}[-/]\d{1,2}[-/]\d|\d+\s*月\s*\d+\s*[日号]|\d{4}\s*年(?!\s*\d+\s*月)|"
    r"\b(?:in|during|for)\s+\d{4}(?![\d/-])|(?:低于|超过|小于|高于|[<>≤≥])\s*\d|"
    r"围栏内|区域内|范围内|每天|每日|按日", re.I
)


def requested_scopes(question, known):
    """Return (vessel, YYYY-MM) pairs in question order. None means all."""
    vessels = list(vessel_mentions(question, known))
    months = [(pos, f"{y:04d}-{m:02d}") for pos, (y, m) in month_mentions(question)]
    ids = [v for _, v in vessels]
    dates = [m for _, m in months]
    if len(ids) == len(dates) > 1 and not _MATRIX.search(question):
        order = sorted([(pos, "v") for pos, _ in vessels] + [(pos, "m") for pos, _ in months])
        pattern = "".join(kind for _, kind in order)
        if pattern in ("vm" * len(ids), "mv" * len(ids)) or _PAIRED.search(question):
            yield from dict.fromkeys(zip(ids, dates))
            return
    # Two independent lists imply a matrix. A shared vessel or month broadcasts.
    yield from product(dict.fromkeys(ids or [None]), dict.fromkeys(dates or [None]))


# Only these scalar requests opt into deterministic rendering. Rankings, maps,
# free-form analyses etc. keep the provider's text and the usual scope checks.
_FIELDS = {
    "n_points": ("轨迹点数", "个", re.compile(
        r"(?:轨迹点|数据点|采样点|记录|观测点|AIS点)的?(?:个数|总数|数量|数|(?:各|分别)?[为是有]?(?:多少|几))|"
        r"\d+(?:个|条)(?:AIS)?(?:轨迹点|数据点|采样点|记录)|"
        r"(?:多少|几)(?:个|条|笔)?(?:AIS)?(?:轨迹点|数据点|采样点|观测点|点|记录|条数据|报文)|"
        r"(?<!停泊)(?<!低速)点数|(?:howmany|numberof|total)(?:ais|track|data|trajectory|sample)*(?:points|records|observations)|"
        r"(?:point|record)count|count(?:the|of)?(?:ais|track|data)?(?:points|records)|n_points", re.I)),
    "n_stopped_points": ("低速点数", "个", re.compile(
        r"(?:低速|停泊)点(?:的)?(?:个数|总数|数量|数|有?多少|有?几)|"
        r"(?:多少|几)个?(?:低速|停泊)点|(?:howmany|numberof)(?:stopped|low-speed)points", re.I)),
    "stopped_ratio_pct": ("低速点占比", "%", re.compile(r"停泊率|(?:低速|停泊)点(?:占比|比例)|stoppedratio", re.I)),
    "sog_mean": ("平均航速", "节", re.compile(r"平均(?:航速|速度)|(?:mean|average)speed", re.I)),
    "sog_max": ("最高航速", "节", re.compile(r"(?:最高|最大)(?:航速|速度)|max(?:imum)?speed", re.I)),
    "total_distance_nm": ("估算航程", "海里", re.compile(r"(?:估算|总)航程|totaldistance", re.I)),
    "duration_hours": ("观测跨度", "小时", re.compile(r"观测跨度|记录跨度|observationduration", re.I)),
}


def _metrics(question, has_vessel):
    text = re.sub(r"\s+", "", question)
    if not has_vessel and re.search(r"哪些|哪艘|哪条船|排名|排行|前\d|top\d|which", text, re.I):
        return []
    if has_vessel and re.search(r"统计摘要|统计概况|vesselsummary", text, re.I):
        return list(_FIELDS)
    return [key for key, (_, _, pattern) in _FIELDS.items() if pattern.search(text)]


def _rows(name, args, result):
    """Yield only facts the tool actually measured, never infer from a Top-N."""
    if name == "vessel_summary":
        yield result
    elif name == "compare_vessels":
        yield from result["comparison"].values()
    elif name == "dataset_overview":
        yield {"n_points": result["total_points"], "sog_mean": result["sog_overall_mean"],
               "sog_max": result["sog_overall_max"], "stopped_ratio_pct": result["stopped_ratio_pct"]}
    elif name == "get_stop_points":
        row = {"vessel_id": args.get("vessel_id"), "n_points": result["total_scope_points"]}
        if result["threshold"] == 0.5:
            row["n_stopped_points"] = result["total_stop_points"]
        yield row
    elif name == "generate_monthly_report":
        yield {"n_points": result["total_points"]}
    elif name == "vessels_by_month" and result["vessels"]:
        yield {"n_points": sum(row["n_points"] for row in result["vessels"])}
    for field in ("vessels", "ranking", "top_distance", "top_speed"):
        for row in result.get(field, ()):
            if "stopped_ratio" in row:  # registry naming
                row = {**row, "stopped_ratio_pct": row["stopped_ratio"], "sog_max": row["sog_range"][1]}
            yield row


def _observations(log):
    scopes, facts = set(), {}
    for index, call in enumerate(log, 1):
        args, result = call["arguments"], call["result"]
        if "error" in result or result.get("direct"):
            continue
        month = f"{args['year']:04d}-{args['month']:02d}" if "year" in args else None
        ids = set(args.get("vessel_ids", ())) | set(result.get("vessel_ids", ()))
        if "vessel_id" in args:
            ids.add(args["vessel_id"])
        for row in _rows(call["name"], args, result):
            vid = row.get("vessel_id")
            ids.add(vid)
            for metric in _FIELDS.keys() & row.keys():
                facts.setdefault((vid, month, metric), (row[metric], index))
        scopes.add((None, month))
        scopes.update((vid, month) for vid in ids)
    return scopes, facts


def grounded_answer(question, known, log, draft):
    """Return (answer, cited facts), or None if a required scope/metric is missing."""
    scopes, facts = _observations(log)
    metrics = _metrics(question, any(vessel_mentions(question, known)))
    if metrics and _UNSUPPORTED_SCOPE.search(question):
        return None  # global/monthly totals cannot prove a more specific claim
    evidence, lines = [], []
    for vid, month in requested_scopes(question, known):
        if (vid, month) not in scopes:
            return None
        if not metrics:
            continue
        parts = []
        for key in metrics:
            if (vid, month, key) not in facts:
                return None
            value, index = facts[vid, month, key]
            label, unit, _ = _FIELDS[key]
            evidence.append(dict(vessel_id=vid, month=month, metric=key,
                                 value=value, unit=unit, call=index))
            parts.append(f"{label} {value} {unit}")
        subject = f"船 {vid}" if vid is not None else "全部船只"
        lines.append(f"{subject}（{month or '全期'}）" + "，".join(parts) + "。")
    if not metrics:
        return draft, []
    if len(evidence) == 1 and draft == str(evidence[0]["value"]):
        return draft, evidence
    if len(lines) > 1 and metrics == ["n_points"] and re.search(r"合计|加起来|总共|combined", question, re.I):
        lines.append(f"合计 {sum(item['value'] for item in evidence)} 个轨迹点。")
    return "\n\n".join(lines), evidence
