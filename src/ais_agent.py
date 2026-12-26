"""
AIS 自然语言 Agent（基于 LLM Function Calling）

让 LLM 把用户的自然语言问题解析为对 AISQuery / AISLoader 函数的调用，
然后再把函数返回的结构化数据交给 LLM 生成自然语言回答。
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pandas as pd
from openai import OpenAI

from src.ais_loader import AISLoader
from src.agent_contract import is_concept, requested_months, tool_schemas, utc_timestamp, validate_arguments
from src.vector_store import requested_vessels
from src.ais_query import AISQuery
from src.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from src.stay_point_detection import detect_anchor_clusters
from src.voyage_segmentation import segment_voyages


SYSTEM_PROMPT = """你是一个 VTS 海事 AIS 数据查询助手，只能基于实际数据集回答。

【核心规则】
1. 凡是涉及数据集/船只/航速/航向/停泊/航程/时间/地点的问题，
   你**必须调用工具**获取真实数据，不要凭知识库或常识编造。
2. 你**只能通过工具获取数据**，你本身不知道任何船只的具体数字。
3. 调用工具后，用工具返回的 JSON 数据用中文自然语言回答用户。
4. 回答时引用具体数字：船只ID、数据点数、平均航速、停泊率、估算航程等。
5. 工具返回空结果/错误时，老实告诉用户"未找到"，不要瞎编。
6. 简明扼要，必要时可用列表展示。
7. 指定年月的摘要、对比、排名、停泊、聚类、航次分析必须同时传 year 和 month。
   月度航次只统计月内观测到的部分。不要用全期数据回答月度问题。

【工具使用指南】
- list_vessels：列出船只概要（最多100条）
- vessel_summary：单船统计（必须有 vessel_id）
- vessels_by_month：按年月筛选活跃船
- vessels_by_area：按经纬度矩形筛选
- vessels_by_time：按时间窗口筛选
- dataset_overview：数据集整体概况（无参数）
- compare_vessels：多船对比（vessel_ids 数组）
- direct_answer：仅当问题**完全不需要数据**（如概念解释、术语定义）时才使用

【严格禁止】
- 禁止不调工具就回答"知识库未找到"——知识库里有 AIS 字段说明文档，不是这个用途。
- 禁止基于常识/猜测说船只数字。
"""


# ============================================================
# 工具定义（OpenAI Function Calling Schema）
# ============================================================
TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_vessels",
            "description": "列出所有船只的概要信息（最多 limit 条）。通常用于'有哪些船'、'数据中有多少船'这类问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "最多返回多少条，默认 20，最多 100",
                        "default": 20,
                        "minimum": 1,
                        "maximum": 100,
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vessel_summary",
            "description": "获取指定渔船 ID 的统计摘要，包括数据点数、平均/最高航速、停泊率、估算航程、地理范围等。",
            "parameters": {
                "type": "object",
                "properties": {
                    "vessel_id": {
                        "type": "integer",
                        "description": "渔船 ID（数字），例如 18330",
                    }
                },
                "required": ["vessel_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vessels_by_month",
            "description": "查询某年某月活跃的船只列表。例如'2020年10月有哪些船'。",
            "parameters": {
                "type": "object",
                "properties": {
                    "year": {"type": "integer", "description": "年份，例如 2020"},
                    "month": {"type": "integer", "description": "月份 1-12"},
                },
                "required": ["year", "month"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vessels_by_area",
            "description": "查询指定地理矩形范围内出现过的船只。坐标单位是度。",
            "parameters": {
                "type": "object",
                "properties": {
                    "lat_min": {"type": "number"},
                    "lat_max": {"type": "number"},
                    "lon_min": {"type": "number"},
                    "lon_max": {"type": "number"},
                },
                "required": ["lat_min", "lat_max", "lon_min", "lon_max"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vessels_by_time",
            "description": "查询指定时间窗口内活跃的船只 ID 列表。时间格式 ISO8601，例如 '2020-10-15 12:00:00'。",
            "parameters": {
                "type": "object",
                "properties": {
                    "time_start": {"type": "string"},
                    "time_end": {"type": "string"},
                },
                "required": ["time_start", "time_end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "dataset_overview",
            "description": "获取数据集整体概况：船只总数、轨迹点总数、时间范围、平均航速等。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_vessels",
            "description": "对比多艘船的统计信息（最多 10 艘）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "vessel_ids": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "渔船 ID 列表",
                    }
                },
                "required": ["vessel_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rank_vessels",
            "description": "按航程、航行时长、最高航速、停泊率、轨迹点数或平均航速对船只进行排行。",
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {
                        "type": "string",
                        "enum": ["distance", "duration", "max_speed", "stopped_ratio", "points", "avg_speed"],
                        "description": "排序指标：distance=估算航程，duration=航行时长，max_speed=最高航速，stopped_ratio=停泊率，points=轨迹点数，avg_speed=平均航速",
                        "default": "distance",
                    },
                    "top_n": {
                        "type": "integer",
                        "description": "返回前多少名，默认 10，最多 50",
                        "default": 10,
                        "minimum": 1,
                        "maximum": 50,
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stop_points",
            "description": "查询停泊/低速 AIS 点分布，可按船只筛选，并返回样例点和船只停泊点排行。",
            "parameters": {
                "type": "object",
                "properties": {
                    "vessel_id": {"type": "integer", "description": "可选船只 ID"},
                    "threshold": {"type": "number", "description": "低速阈值 kn，默认 0.5", "default": 0.5},
                    "limit": {"type": "integer", "description": "样例点数量，默认 10，最多 50", "default": 10},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_anchor_clusters",
            "description": "基于低速 AIS 点执行 DBSCAN 聚类，识别疑似锚地/停留区。",
            "parameters": {
                "type": "object",
                "properties": {
                    "vessel_ids": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "可选船只 ID 列表；不传则分析全量数据",
                    },
                    "stop_threshold": {"type": "number", "description": "低速阈值 kn，默认 0.5", "default": 0.5},
                    "eps_nm": {"type": "number", "description": "DBSCAN 半径，单位海里，默认 1.0", "default": 1.0},
                    "min_samples": {"type": "integer", "description": "成簇最小点数，默认 20", "default": 20},
                    "top_n": {"type": "integer", "description": "返回前多少个簇，默认 10", "default": 10},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "segment_voyages",
            "description": "按连续低速停泊边界识别指定船只的航次，并返回每段航次的起止时间、航程、航速。",
            "parameters": {
                "type": "object",
                "properties": {
                    "vessel_id": {"type": "integer", "description": "船只 ID"},
                    "stop_threshold": {"type": "number", "description": "低速阈值 kn，默认 0.5", "default": 0.5},
                    "min_stop_hours": {"type": "number", "description": "停泊边界最小时长，默认 3 小时", "default": 3.0},
                    "min_trip_hours": {"type": "number", "description": "最短航次时长，默认 1 小时", "default": 1.0},
                },
                "required": ["vessel_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_monthly_report",
            "description": "生成指定年月的 AIS 月度活动报告文本，包含活跃船只、轨迹点、停泊率、航程排行和最高航速排行。",
            "parameters": {
                "type": "object",
                "properties": {
                    "year": {"type": "integer", "description": "年份，例如 2020"},
                    "month": {"type": "integer", "description": "月份 1-12"},
                    "top_n": {"type": "integer", "description": "排行返回前多少名，默认 10", "default": 10},
                },
                "required": ["year", "month"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "direct_answer",
            "description": "当用户的问题是纯概念解释、术语定义、方法论咨询，不涉及任何具体船只数据时，使用此工具直接回答。",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": "对用户问题的直接回答",
                    }
                },
                "required": ["answer"],
            },
        },
    },
]

TOOL_PARAMETERS = tool_schemas(TOOLS_SCHEMA)


class AISAgent:
    """基于 Function Calling 的 AIS 自然语言 Agent。"""

    def __init__(self, ais_query: AISQuery, ais_loader: AISLoader):
        self.ais_query = ais_query
        self.ais_loader = ais_loader
        self._client: Optional[OpenAI] = None

    @staticmethod
    def is_llm_available() -> bool:
        return bool(LLM_API_KEY)

    def has_llm(self) -> bool:
        """实例方法版本。"""
        return self.is_llm_available()

    def _build_client(self) -> Optional[OpenAI]:
        if not LLM_API_KEY:
            return None
        if self._client is None:
            kwargs = {"api_key": LLM_API_KEY, "timeout": 45, "max_retries": 1}
            if LLM_BASE_URL:
                kwargs["base_url"] = LLM_BASE_URL
            self._client = OpenAI(**kwargs)
        return self._client

    # --------------------------------------------------------
    # 工具实际执行
    # --------------------------------------------------------
    def _execute_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        try:
            validate_arguments(TOOL_PARAMETERS.get(name), arguments)
            ids = arguments.get("vessel_ids", [])
            if "vessel_id" in arguments:
                ids = [arguments["vessel_id"]]
            if ids:
                missing = set(ids) - {m["vessel_id"] for m in self.ais_loader.registry}
                if missing:
                    return {"error": f"未找到船只 {sorted(missing)} 的数据"}
            result = self._run_tool(name, arguments)
            if "year" in arguments and "error" not in result:
                result.update(year=arguments["year"], month=arguments["month"])
            return json.loads(json.dumps(result, ensure_ascii=False, allow_nan=False, default=str))
        except ValueError as exc:
            return {"error": str(exc)}
        except Exception:
            return {"error": "工具执行失败，请检查查询范围和数据文件"}

    def _run_tool(self, name, arguments):
        scope = (f"{arguments['year']:04d}-{arguments['month']:02d}"
                 if "year" in arguments else None)
        if name == "list_vessels":
            limit = int(arguments.get("limit", 20))
            return {
                "vessels": self.ais_loader.registry[:limit],
                "total_vessels": len(self.ais_loader.registry),
                "returned": min(limit, len(self.ais_loader.registry)),
            }

        if name == "vessel_summary":
            vid = int(arguments["vessel_id"])
            summary = self.ais_query.vessel_summary(vid, month=scope)
            if not summary:
                return {"error": f"未找到渔船 {vid} 的数据"}
            return summary

        if name == "vessels_by_month":
            year = int(arguments["year"])
            month = int(arguments["month"])
            vessels = self.ais_loader.get_vessels_by_month(year, month)
            return {
                "year": year,
                "month": month,
                "n_vessels": len(vessels),
                "vessels": vessels,
            }

        if name == "vessels_by_area":
            lat_min = float(arguments["lat_min"])
            lat_max = float(arguments["lat_max"])
            lon_min = float(arguments["lon_min"])
            lon_max = float(arguments["lon_max"])
            ids = self.ais_loader.get_vessels_by_area(
                lat_min, lat_max, lon_min, lon_max
            )
            return {
                "bbox": {
                    "lat_min": lat_min, "lat_max": lat_max,
                    "lon_min": lon_min, "lon_max": lon_max,
                },
                "n_vessels": len(ids),
                "vessel_ids": ids,
            }

        if name == "vessels_by_time":
            ts = pd.Timestamp(utc_timestamp(arguments["time_start"]))
            te = pd.Timestamp(utc_timestamp(arguments["time_end"]))
            ids = self.ais_loader.get_vessels_by_time(ts, te)
            return {
                "time_start": str(ts),
                "time_end": str(te),
                "n_vessels": len(ids),
                "vessel_ids": ids,
            }

        if name == "dataset_overview":
            df = self.ais_query.df
            registry = self.ais_loader.registry
            return {
                "total_vessels": len(registry),
                "total_points": int(len(df)),
                "time_start": str(df["time"].min()),
                "time_end": str(df["time"].max()),
                "sog_overall_mean": round(float(df["sog"].mean()), 2),
                "sog_overall_max": round(float(df["sog"].max()), 2),
                "sog_overall_min": round(float(df["sog"].min()), 2),
                "stopped_ratio_pct": round(
                    float((df["sog"] < 0.5).sum() / len(df) * 100), 1
                ),
                "vessel_id_range": [
                    int(df["vessel_id"].min()),
                    int(df["vessel_id"].max()),
                ],
            }

        if name == "compare_vessels":
            ids = [int(x) for x in arguments["vessel_ids"][:10]]
            comparison = self.ais_query.multi_vessel_comparison(ids, month=scope)
            missing = [vid for vid in ids if not comparison[vid]]
            if missing:
                return {"error": f"所选范围内没有船只 {missing} 的数据"}
            return {"comparison": comparison}

        if name in {"rank_vessels", "get_stop_points", "detect_anchor_clusters"}:
            df = self.ais_loader.month_points(scope) if scope else self.ais_query.df
            ids = ([arguments["vessel_id"]] if "vessel_id" in arguments
                   else arguments.get("vessel_ids", []))
            if ids:
                df = df[df["vessel_id"].isin(ids)]
                if set(ids) - set(df.vessel_id):
                    return {"error": "所选范围内部分船只没有数据"}
            if df.empty:
                return {"error": "所选范围没有 AIS 数据"}

        if name == "rank_vessels":
            metric = arguments.get("metric", "distance")
            top_n = max(1, min(int(arguments.get("top_n", 10)), 50))
            metric_map = {
                "distance": ("total_distance_nm", "估算航程(nm)"),
                "duration": ("duration_hours", "航行时长(h)"),
                "max_speed": ("sog_max", "最高航速(kn)"),
                "stopped_ratio": ("stopped_ratio_pct", "停泊率(%)"),
                "points": ("n_points", "轨迹点数"),
                "avg_speed": ("sog_mean", "平均航速(kn)"),
            }
            sort_key, metric_label = metric_map[metric]
            rows = []
            for summary in self.ais_query.vessel_rows(df):
                rows.append({
                    "vessel_id": int(summary["vessel_id"]),
                    "metric": float(summary[sort_key]),
                    "metric_label": metric_label,
                    "total_distance_nm": summary["total_distance_nm"],
                    "duration_hours": summary["duration_hours"],
                    "sog_mean": summary["sog_mean"],
                    "sog_max": summary["sog_max"],
                    "stopped_ratio_pct": summary["stopped_ratio_pct"],
                    "n_points": summary["n_points"],
                })
            rows = sorted(rows, key=lambda r: r["metric"], reverse=True)[:top_n]
            for idx, row in enumerate(rows, start=1):
                row["rank"] = idx
            return {
                "metric": metric,
                "metric_label": metric_label,
                "top_n": top_n,
                "ranking": rows,
            }

        if name == "get_stop_points":
            threshold = float(arguments.get("threshold", 0.5))
            limit = max(1, min(int(arguments.get("limit", 10)), 50))
            stop_df = df[df["sog"] < threshold].copy()
            sample_cols = ["vessel_id", "time", "lat", "lon", "sog", "cog"]
            sample = stop_df.sort_values("time").head(limit)[sample_cols].copy()
            if len(sample) > 0:
                sample["time"] = pd.to_datetime(sample["time"]).dt.strftime("%Y-%m-%d %H:%M")
            vessel_counts = []
            if len(stop_df) > 0:
                vessel_counts = (
                    stop_df.groupby("vessel_id")
                    .size()
                    .sort_values(ascending=False)
                    .head(10)
                    .reset_index(name="stop_points")
                    .to_dict(orient="records")
                )
            return {
                "threshold": threshold,
                "total_stop_points": int(len(stop_df)),
                "total_scope_points": int(len(df)),
                "n_vessels": int(stop_df["vessel_id"].nunique()) if len(stop_df) else 0,
                "top_vessels_by_stop_points": vessel_counts,
                "sample_points": sample.to_dict(orient="records"),
            }

        if name == "detect_anchor_clusters":
            stop_threshold = float(arguments.get("stop_threshold", 0.5))
            eps_nm = float(arguments.get("eps_nm", 1.0))
            min_samples = int(arguments.get("min_samples", 20))
            top_n = max(1, min(int(arguments.get("top_n", 10)), 30))
            clusters, clustered_points = detect_anchor_clusters(
                df,
                stop_threshold=stop_threshold,
                eps_nm=eps_nm,
                min_samples=min_samples,
            )
            return {
                "parameters": {
                    "stop_threshold": stop_threshold,
                    "eps_nm": eps_nm,
                    "min_samples": min_samples,
                },
                "n_clusters": int(len(clusters)),
                "n_low_speed_points": int(len(clustered_points)),
                "n_noise_points": int((clustered_points["cluster_id"] == -1).sum()) if len(clustered_points) else 0,
                "clusters": clusters.head(top_n).to_dict(orient="records"),
            }

        if name == "segment_voyages":
            vid = int(arguments["vessel_id"])
            traj = self.ais_query.get_trajectory(vid, month=scope)
            if len(traj) == 0:
                return {"error": f"未找到渔船 {vid} 的数据"}
            voyages = segment_voyages(
                traj,
                stop_threshold=float(arguments.get("stop_threshold", 0.5)),
                min_stop_hours=float(arguments.get("min_stop_hours", 3.0)),
                min_trip_hours=float(arguments.get("min_trip_hours", 1.0)),
            )
            return {
                "vessel_id": vid,
                "n_voyages": int(len(voyages)),
                "total_distance_nm": round(float(voyages["distance_nm"].sum()), 1) if len(voyages) else 0.0,
                "total_duration_h": round(float(voyages["duration_h"].sum()), 1) if len(voyages) else 0.0,
                "voyages": voyages.head(20).to_dict(orient="records"),
            }

        if name == "generate_monthly_report":
            year = int(arguments["year"])
            month = int(arguments["month"])
            top_n = max(1, min(int(arguments.get("top_n", 10)), 20))
            df = self.ais_loader.month_points(f"{year:04d}-{month:02d}")
            if len(df) == 0:
                return {"error": f"{year}-{month:02d} 没有 AIS 数据"}

            rank_df = pd.DataFrame(self.ais_query.vessel_rows(df))
            top_distance = rank_df.sort_values("total_distance_nm", ascending=False, kind="stable").head(top_n)
            top_speed = rank_df.sort_values("sog_max", ascending=False, kind="stable").head(top_n)
            report = [
                f"# VTS 月度 AIS 活动报告（{year}-{month:02d}）",
                f"- 活跃船只数：{df['vessel_id'].nunique()} 艘",
                f"- AIS 轨迹点数：{len(df):,} 个",
                f"- 记录时间范围：{df['time'].min()} 至 {df['time'].max()}",
                f"- 平均航速：{float(df['sog'].mean()):.1f} kn",
                f"- 最高航速：{float(df['sog'].max()):.1f} kn",
                f"- 停泊点占比：{float((df['sog'] < 0.5).sum() / len(df) * 100):.1f}%",
                "",
                f"## 估算航程 Top {top_n}",
            ]
            for idx, row in enumerate(top_distance.to_dict(orient="records"), start=1):
                report.append(
                    f"{idx}. 船 {int(row['vessel_id'])}：{row['total_distance_nm']} nm，"
                    f"活跃 {row['duration_hours']} h，停泊率 {row['stopped_ratio_pct']}%"
                )
            report.extend(["", f"## 最高航速 Top {top_n}"])
            for idx, row in enumerate(top_speed.to_dict(orient="records"), start=1):
                report.append(
                    f"{idx}. 船 {int(row['vessel_id'])}：最高 {row['sog_max']} kn，"
                    f"平均 {row['sog_mean']} kn"
                )
            return {
                "year": year,
                "month": month,
                "report_text": "\n".join(report),
                "top_distance": top_distance.to_dict(orient="records"),
                "top_speed": top_speed.to_dict(orient="records"),
            }

        if name == "direct_answer":
            # 这是一个“放行”工具：让 LLM 在不需要数据时合法地直接答
            return {"direct": True, "answer": arguments.get("answer", "")}

        return {"error": f"未知工具: {name}"}


    def ask(self, question: str, chat_history: Optional[List[Dict[str, str]]] = None) -> dict:
        """Only release a data answer after a successful query covering requested IDs."""
        log = []

        def finish(status, answer):
            return {"answer": answer, "tool_calls": log, "available": status != "disabled", "status": status}

        def failed():
            return finish("error", "模型调用失败，请检查服务连接和模型配置。")

        try:
            client = self._build_client()
        except Exception:
            return failed()
        if client is None:
            return finish("disabled", "请在项目 .env 文件中配置 LLM_API_KEY 并重启后再试。")

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(
            {"role": m["role"], "content": m["content"][:4000]}
            for m in (chat_history or [])[-8:]
            if m.get("role") in {"user", "assistant"} and isinstance(m.get("content"), str)
        )
        messages.append({"role": "user", "content": question})
        targets = set(requested_vessels(question, [v["vessel_id"] for v in self.ais_loader.registry]))
        months = requested_months(question)
        covered = set()
        monthly_evidence = {}
        successful = False
        prompted = False
        for _ in range(5):
            try:
                reply = client.chat.completions.create(
                    model=LLM_MODEL, messages=messages, tools=TOOLS_SCHEMA,
                    tool_choice="auto", temperature=0.1,
                ).choices[0].message
                calls = reply.tool_calls or []
                content = (reply.content or "").strip()
            except Exception:
                return failed()
            if not calls:
                scoped = all(month in monthly_evidence and targets <= monthly_evidence[month]
                             for month in months)
                if successful and scoped and targets <= covered and content:
                    return finish("data", content)
                if prompted or log:
                    break
                prompted = True
                messages.append({"role": "user", "content": "请先调用对应数据工具。仅定义类问题可使用 direct_answer。"})
                continue

            if len(calls) > 8 or len(log) + len(calls) > 16:
                break
            messages.append({
                "role": "assistant", "content": "",
                "tool_calls": [
                    {"id": call.id, "type": "function",
                     "function": {"name": call.function.name, "arguments": call.function.arguments}}
                    for call in calls
                ],
            })
            successful = True
            for call in calls:
                name = call.function.name
                try:
                    raw = call.function.arguments
                    if not isinstance(raw, str) or len(raw) > 16384:
                        raise ValueError()
                    args = json.loads(raw)
                except (ValueError, RecursionError):
                    args = None
                if not isinstance(args, dict):
                    result = {"error": "参数必须是有效 JSON 对象"}
                elif name == "direct_answer" and (len(calls) != 1 or log or not is_concept(question)):
                    result = {"error": "请使用数据工具核实问题"}
                else:
                    result = self._execute_tool(name, args)
                log.append({"name": name, "arguments": args if "error" not in result else {}, "result": result})
                if result.get("direct"):
                    return finish("concept", result["answer"])
                if "error" in result:
                    successful = False
                else:
                    ids = set(args.get("vessel_ids", [])) | set(result.get("vessel_ids", []))
                    if "vessel_id" in args:
                        ids.add(args["vessel_id"])
                    for collection in ("vessels", "ranking", "top_distance", "top_speed"):
                        ids.update(v["vessel_id"] for v in result.get(collection, []))
                    covered.update(ids)
                    if "year" in args:
                        month = (args["year"], args["month"])
                        monthly_evidence.setdefault(month, set()).update(ids)
                messages.append({
                    "role": "tool", "name": name, "tool_call_id": call.id,
                    "content": json.dumps(result, ensure_ascii=False, allow_nan=False),
                })

        errors = [entry["result"]["error"] for entry in log if "error" in entry["result"]]
        detail = errors[-1] if errors and not successful else "没有覆盖问题的有效查询结果"
        return finish("unverified", f"无法核实数据。{detail}，请检查船号和查询范围。")
