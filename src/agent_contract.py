"""Limits shared by the provider schema and local AIS tool dispatcher."""
from datetime import datetime, timezone
import math
import re


# Recognize explicit calendar months, without truncating a full date to its month.
_MONTH = re.compile(
    r"(?<!\d)(\d{4})(?:\s*年\s*(\d{1,2})\s*月(?!\s*\d{1,2}\s*[日号])"
    r"|[-/](\d{1,2})(?!\d|[-/]\d))"
)


def month_mentions(question: str):
    """Keep offsets and repeated months for pairing with vessel mentions."""
    for match in _MONTH.finditer(question):
        year, zh, numeric = match.groups()
        yield match.start(), (int(year), int(zh or numeric))


def requested_months(question: str) -> set[tuple[int, int]]:
    return {value for _, value in month_mentions(question)}


def tool_schemas(tools):
    limits = {
        "vessel_id": (1, 999_999_999),
        "year": (1678, 2261), "month": (1, 12),
        "lat_min": (-90, 90), "lat_max": (-90, 90),
        "lon_min": (-180, 180), "lon_max": (-180, 180),
        "threshold": (0, 100), "stop_threshold": (0.01, 5),
        "eps_nm": (0.01, 10), "min_samples": (1, 10000),
        "min_stop_hours": (0, 8760), "min_trip_hours": (0, 8760),
    }
    schemas = {}
    for tool in tools:
        name = tool["function"]["name"]
        spec = tool["function"]["parameters"]
        spec["additionalProperties"] = False
        if name in {"vessel_summary", "compare_vessels", "rank_vessels",
                    "get_stop_points", "detect_anchor_clusters", "segment_voyages"}:
            spec["properties"].update(
                year={"type": "integer", "description": "按月统计时必须同时提供年、月"},
                month={"type": "integer", "description": "月份 1-12，与 year 一起提供"},
            )
        for key, prop in spec["properties"].items():
            if key == "vessel_ids":
                prop.update(minItems=2 if name == "compare_vessels" else 1,
                            maxItems=10 if name == "compare_vessels" else 20, uniqueItems=True)
            elif key == "limit":
                prop.update(minimum=1, maximum=100 if name == "list_vessels" else 50)
            elif key == "top_n":
                prop.update(minimum=1, maximum={"rank_vessels": 50,
                            "detect_anchor_clusters": 30, "generate_monthly_report": 20}[name])
            elif key in limits:
                prop.update(minimum=limits[key][0], maximum=limits[key][1])
        schemas[name] = spec
    return schemas


def utc_timestamp(value: str) -> datetime:
    try:
        instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("请提供 ISO 日期或时间") from exc
    return instant.astimezone(timezone.utc).replace(tzinfo=None) if instant.tzinfo else instant


def validate_arguments(schema, args):
    if not schema or not isinstance(args, dict):
        raise ValueError("工具名称或参数格式错误")
    properties = schema["properties"]
    if args.keys() - properties.keys() or set(schema["required"]) - args.keys():
        raise ValueError("工具参数缺失或包含未知字段")
    for key, value in args.items():
        prop = properties[key]
        kind = prop["type"]
        if kind == "array":
            valid = (
                isinstance(value, list) and prop["minItems"] <= len(value) <= prop["maxItems"]
                and all(type(v) is int and 1 <= v <= 999_999_999 for v in value)
                and len(set(value)) == len(value)
            )
        elif kind == "string":
            valid = isinstance(value, str) and bool(value.strip()) and len(value) <= 4000
        else:
            valid = (
                (type(value) is int or (kind == "number" and type(value) is float))
                and prop["minimum"] <= value <= prop["maximum"] and math.isfinite(value)
            )
        if not valid or ("enum" in prop and value not in prop["enum"]):
            raise ValueError(f"参数 {key} 的类型或取值无效")
    if ("year" in args) != ("month" in args):
        raise ValueError("按月查询时需同时提供年和月")
    if "time_start" in args and utc_timestamp(args["time_start"]) > utc_timestamp(args["time_end"]):
        raise ValueError("开始时间不能晚于结束时间")
    if "lat_min" in args and (args["lat_min"] > args["lat_max"] or args["lon_min"] > args["lon_max"]):
        raise ValueError("经纬度范围无效")


def is_concept(question: str) -> bool:
    return bool(
        re.search(r"是什么|什么是|解释|定义|含义|区别|what (?:is|are)|define|explain", question, re.I)
        and not re.search(r"\d|统计|平均|最高|最低|多少|排名|数据集|本月|这艘|哪艘|几艘|how many|average|dataset", question, re.I)
    )
