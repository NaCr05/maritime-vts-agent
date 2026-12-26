"""Offline agent contract checks. Only the provider responses are scripted."""
from types import SimpleNamespace as NS
import json

import pytest

from src.ais_agent import AISAgent, TOOLS_SCHEMA
from src.ais_query import AISQuery


@pytest.fixture(scope="module")
def agent():
    query = AISQuery().load()
    return AISAgent(query, query.loader)


@pytest.mark.parametrize("name,args", [
    ("compare_vessels", {"vessel_ids": [18330, 99999]}),
    ("get_stop_points", {"vessel_id": 99999}),
    ("detect_anchor_clusters", {"vessel_ids": []}),
    ("detect_anchor_clusters", {"eps_nm": 10000}),
    ("detect_anchor_clusters", {"min_samples": 0}),
    ("vessel_summary", {"vessel_id": 18330.9}),
    ("vessels_by_month", {"year": 2020, "month": True}),
    ("vessels_by_time", {"time_start": "2020-03-02", "time_end": "2020-03-01"}),
    ("vessels_by_area", {"lat_min": 100, "lat_max": 50, "lon_min": 0, "lon_max": 1}),
    ("rank_vessels", {"metric": "made_up"}),
    ("list_vessels", {"limit": -1}),
    ("list_vessels", {"limit": 500}),
    ("get_stop_points", {"threshold": float("nan")}),
    ("dataset_overview", {"unknown": True}),
    ("segment_voyages", {"vessel_id": 18330, "min_trip_hours": -1}),
    ("generate_monthly_report", {"year": 2020, "month": 0}),
    ("direct_answer", {"answer": " "}),
    ("unknown", {}),
])
def test_bad_arguments_rejected_before_data_work(agent, name, args):
    assert "error" in agent._execute_tool(name, args)


def test_every_tool_has_a_json_ready_success_case(agent):
    cases = {
        "dataset_overview": {}, "vessel_summary": {"vessel_id": 18330},
        "vessels_by_month": {"year": 2020, "month": 11},
        "vessels_by_area": {"lat_min": 20, "lat_max": 35, "lon_min": 120, "lon_max": 130},
        "vessels_by_time": {"time_start": "2020-11-01T00:00:00Z", "time_end": "2020-11-02T08:00:00+08:00"},
        "list_vessels": {"limit": 1}, "compare_vessels": {"vessel_ids": [18330, 18331]},
        "rank_vessels": {"metric": "points", "top_n": 2}, "get_stop_points": {"limit": 2},
        "detect_anchor_clusters": {"vessel_ids": [18330], "min_samples": 2},
        "segment_voyages": {"vessel_id": 18330}, "generate_monthly_report": {"year": 2020, "month": 11},
        "direct_answer": {"answer": "AIS"},
    }
    assert set(cases) == {t["function"]["name"] for t in TOOLS_SCHEMA}
    outputs = {}
    for name, args in cases.items():
        result = agent._execute_tool(name, args)
        assert "error" not in result, (name, result)
        json.dumps(result, allow_nan=False)
        outputs[name] = result
    assert outputs["dataset_overview"]["total_points"] == 131907
    assert outputs["vessel_summary"]["n_points"] == 1880
    assert outputs["vessels_by_time"]["vessel_ids"] == [18330]
    assert outputs["vessels_by_month"]["vessels"][0]["n_points"] == 74
    assert outputs["generate_monthly_report"]["top_distance"][0]["n_points"] == 74
    assert len(outputs["rank_vessels"]["ranking"]) == 2


def call(name, arguments="{}"):
    return NS(id=f"tool_{name}", function=NS(name=name, arguments=arguments))


def ask(agent, monkeypatch, *replies, question="船18330有多少轨迹点？"):
    responses = iter(replies)
    def create(**kwargs):
        reply = next(responses)
        if isinstance(reply, Exception):
            raise reply
        message = NS(content=reply, tool_calls=None) if isinstance(reply, str) else NS(content=None, tool_calls=reply)
        return NS(choices=[NS(message=message)])

    client = NS(chat=NS(completions=NS(create=create)))
    monkeypatch.setattr(agent, "_build_client", lambda: client)
    return agent.ask(question)


@pytest.mark.parametrize("reply", [
    "捏造",
    [call("list_vessels", "{")],
    [call("dataset_overview", "null")],
    [call("vessel_summary", '{"vessel_id":99999}')],
    [call("vessel_summary", '{"vessel_id":18331}')],
    [call("direct_answer", '{"answer":"捏造"}')],
    [call("dataset_overview"), call("direct_answer", '{"answer":"捏造"}')],
])
def test_no_fabricated_answer_from_failed_query(agent, monkeypatch, reply):
    result = ask(agent, monkeypatch, reply, "捏造", "捏造")
    assert "捏造" not in result["answer"]
    assert result["status"] == "unverified"


def test_valid_followup_and_concept(agent, monkeypatch):
    result = ask(agent, monkeypatch, [call("vessel_summary", '{"vessel_id":18330}')], "1880")
    assert result["answer"] == "1880"
    assert result["status"] == "data"
    result = ask(agent, monkeypatch, [call("direct_answer", '{"answer":"自动识别系统"}')], question="什么是AIS？")
    assert result["status"] == "concept"
    assert result["answer"] == "自动识别系统"


def test_tool_failure_can_be_corrected(agent, monkeypatch):
    result = ask(agent, monkeypatch, [call("list_vessels", "{")],
                 [call("vessel_summary", '{"vessel_id":18330}')], "1880")
    assert result["answer"] == "1880"
    assert "error" in result["tool_calls"][0]["result"]


def test_provider_error_not_echoed(agent, monkeypatch):
    result = ask(agent, monkeypatch, RuntimeError("sensitive-provider-response"))
    assert "sensitive" not in str(result)
    assert result["status"] == "error"


def test_month_parameters_apply_to_the_whole_query(agent):
    when = {"year": 2020, "month": 11}
    ship = {"vessel_id": 18330, **when}
    for field in when:
        assert "error" in agent._execute_tool("vessel_summary", {"vessel_id": 18330, field: when[field]})
    assert "error" in agent._execute_tool("vessel_summary", {**ship, "year": 2010})
    summary = agent._execute_tool("vessel_summary", ship)
    assert summary["n_points"] == 74 and summary["month"] == 11
    assert agent._execute_tool("get_stop_points", ship)["total_scope_points"] == 74
    assert agent._execute_tool("segment_voyages", ship)["month"] == 11
    assert agent._execute_tool("detect_anchor_clusters", {**when, "vessel_ids": [18330]})["month"] == 11
    ranking = agent._execute_tool("rank_vessels", {**when, "metric": "points"})
    assert ranking["ranking"][0]["n_points"] == 74
    comparison = agent._execute_tool("compare_vessels", {"vessel_ids": [18330, 18331], **when})
    assert "error" in comparison  # vessel 18331 has no observations this month


@pytest.mark.parametrize("month_text", ["2020-11", "2020年11月", "2020/11"])
def test_unscoped_or_wrong_month_tool_cannot_answer(agent, monkeypatch, month_text):
    question = f"船18330在{month_text}有多少轨迹点？"
    for params in ('{"vessel_id":18330}', '{"vessel_id":18330,"year":2020,"month":10}'):
        result = ask(agent, monkeypatch, [call("vessel_summary", params)], "1880", question=question)
        assert result["status"] == "unverified" and "1880" not in result["answer"]
    result = ask(agent, monkeypatch, [call("vessel_summary", '{"vessel_id":18330,"year":2020,"month":11}')],
                 "74", question=question)
    assert result["status"] == "data" and result["answer"] == "74"
