"""End-to-end checks with real AIS observations and a scripted provider."""
from functools import lru_cache
from itertools import combinations
import json
from types import SimpleNamespace as NS

import pytest

from src.ais_agent import AISAgent
from src.ais_query import AISQuery


@pytest.fixture(scope="module")
def agent():
    query = AISQuery().load()
    return AISAgent(query, query.loader)


def tool(name, **args):
    return NS(id=f"t_{name}_{args.get('vessel_id')}_{args.get('month')}",
              function=NS(name=name, arguments=json.dumps(args)))


def summary(vessel=18330, year=2020, month=11):
    return tool("vessel_summary", vessel_id=vessel, year=year, month=month)


def replay(agent, monkeypatch, question, calls, draft):
    replies = iter([NS(tool_calls=batch, content=None) for batch in calls]
                   + [NS(tool_calls=None, content=draft)])
    def create(**kwargs):
        return NS(choices=[NS(message=next(replies))])

    client = NS(chat=NS(completions=NS(create=create)))
    monkeypatch.setattr(agent, "_build_client", lambda: client)
    return agent.ask(question)


COUNT = "船 18330 在 2020-11 有多少个轨迹点？"
PAIRED = "船 18330 在 2020-11、船 18331 在 2019-08 分别记录了多少个轨迹点？"


@pytest.mark.parametrize("draft", ["75", "船 18330 在 2020-11 有 75 个轨迹点。", "74 个点，另有 999 个点"])
def test_count_comes_from_tool_not_model(agent, monkeypatch, draft):
    out = replay(agent, monkeypatch, COUNT, [[summary()]], draft)
    assert out["status"] == "data"
    assert "74" in out["answer"] and "75" not in out["answer"] and "999" not in out["answer"]


@pytest.mark.parametrize("question", [
    PAIRED,
    "比较船18330在2020年11月与船18331在2019年8月的记录数",
    "2020/11 的船 18330 和 2019/08 的船 18331 各有多少条记录？",
    "船18330和船18331分别在2020-11和2019-08有多少个轨迹点？",
    "How many points for vessel 18330 in 2020-11 and vessel 18331 in 2019-08?",
])
def test_bound_pairs_do_not_require_cross_product(agent, monkeypatch, question):
    out = replay(agent, monkeypatch, question, [[summary(18331, 2019, 8)], [summary()]],
                 "船18330有766条，船18331有74条。")
    assert out["status"] == "data" and "74" in out["answer"] and "766" in out["answer"]
    assert [(e["vessel_id"], e["month"], e["value"], e["call"]) for e in out["evidence"]] == [
        (18330, "2020-11", 74, 2), (18331, "2019-08", 766, 1),
    ]


@pytest.mark.parametrize("question", [
    "船18330和18331在2020-11与2019-08两个月的轨迹点数",
    "船18330在2020-11和船18331在2019-08，请按每艘船每个月给出轨迹点数",
])
def test_explicit_matrix_or_unbound_lists_require_every_pair(agent, monkeypatch, question):
    out = replay(agent, monkeypatch, question, [[summary(), summary(18331, 2019, 8)]], "可疑结论")
    assert out["status"] == "unverified" and "可疑结论" not in out["answer"]


def test_wrong_month_for_one_target_does_not_pass(agent, monkeypatch):
    out = replay(agent, monkeypatch, PAIRED, [[summary(), summary(18331, 2019, 7)]], "74、766")
    assert out["status"] == "unverified"


def test_values_from_nearby_aggregate_do_not_prove_point_count(agent, monkeypatch):
    calls = [tool("segment_voyages", vessel_id=18330, year=2020, month=11)]
    out = replay(agent, monkeypatch, COUNT, [calls], "74")
    assert out["status"] == "unverified"


@pytest.mark.parametrize("name", ["rank_vessels", "vessels_by_month", "generate_monthly_report", "get_stop_points"])
def test_equivalent_evidence_paths(agent, monkeypatch, name):
    args = {"vessel_id": 18330} if name == "get_stop_points" else {}
    out = replay(agent, monkeypatch, COUNT, [[tool(name, year=2020, month=11, **args)]], "75")
    assert out["answer"] != "75" and out["evidence"][0]["value"] == 74
    assert out["evidence"][0]["metric"] == "n_points"


def test_other_month_and_global_cannot_contaminate_count(agent, monkeypatch):
    calls = [summary(18330, 2020, 10), tool("vessel_summary", vessel_id=18330), summary()]
    out = replay(agent, monkeypatch, COUNT, [calls], "1880")
    assert "74" in out["answer"] and "1880" not in out["answer"]
    assert out["evidence"][0]["call"] == 3


def test_one_vessel_two_months_and_comparison(agent, monkeypatch):
    out = replay(agent, monkeypatch, "船18330在2020-10和2020-11的轨迹点数",
                 [[summary(), summary(month=10)]], "月度统计")
    assert [e["value"] for e in out["evidence"]] == [1806, 74]
    out = replay(agent, monkeypatch, "比较船18330和船18331的轨迹点数",
                 [[tool("compare_vessels", vessel_ids=[18330, 18331])]], "985")
    assert [e["value"] for e in out["evidence"]] == [1880, 985]


def test_all_bundled_vessel_month_counts_and_pairs(agent, monkeypatch):
    """Exercise the real dispatcher, caching only the 129 identical CSV queries."""
    query = agent.ais_query
    monkeypatch.setattr(query, "vessel_summary", lru_cache(None)(query.vessel_summary))
    counts = query.df.groupby(["vessel_id", query.df.time.dt.strftime("%Y-%m")]).size()
    cases = [(int(v), m, int(n)) for (v, m), n in counts.items()]
    assert len(cases) == 129

    def check(group, draft):
        question = "、".join(f"船 {v} 在 {m}" for v, m, _ in group) + "分别记录了多少个轨迹点？"
        calls = [summary(v, int(m[:4]), int(m[5:])) for v, m, _ in reversed(group)]
        with monkeypatch.context() as patch:
            out = replay(agent, patch, question, [calls], draft)
        assert out["status"] == "data"
        assert [(e["vessel_id"], e["month"], e["value"]) for e in out["evidence"]] == list(group)
        assert all(str(n) in out["answer"] for _, _, n in group)
        return out["answer"]

    for case in cases:
        assert check([case], str(case[2])) == str(case[2])
        wrong = str(case[2] + 1)
        assert check([case], wrong) != wrong
    for pair in combinations(cases, 2):
        check(pair, "请查看统计结果")


def test_grounded_metrics_and_units(agent, monkeypatch):
    question = "船18330在2020-11的轨迹点数、平均航速和停泊点数"
    out = replay(agent, monkeypatch, question, [[summary()]], "不可信的摘要")
    row = out["tool_calls"][0]["result"]
    assert [(e["metric"], e["value"], e["unit"]) for e in out["evidence"]] == [
        ("n_points", 74, "个"), ("n_stopped_points", row["n_stopped_points"], "个"),
        ("sog_mean", row["sog_mean"], "节"),
    ]
    assert "不可信" not in out["answer"]


def test_aggregate_requires_complete_population(agent, monkeypatch):
    q = "数据集中一共有多少条记录？"
    for call in [tool("list_vessels", limit=1), tool("rank_vessels", top_n=2), summary()]:
        assert replay(agent, monkeypatch, q, [[call]], "74")["status"] == "unverified"
    out = replay(agent, monkeypatch, q, [[tool("dataset_overview")]], "74")
    assert out["evidence"][0]["value"] == 131907


def test_daily_and_global_cannot_use_monthly_totals(agent, monkeypatch):
    for period in ("2020-11-01", "2020年", "全期"):
        q = f"船18330在{period}有多少个轨迹点？"
        assert replay(agent, monkeypatch, q, [[summary()]], "74")["status"] == "unverified"


@pytest.mark.parametrize("question", [
    "船18330在2020年有多少个轨迹点？",
    "船18330在2020-11-01有多少个轨迹点？",
    "How many records for vessel 18330 in 2020?",
    "船18330有多少个速度超过2节的轨迹点，轨迹点数是多少？",
])
def test_global_totals_cannot_answer_filtered_questions(agent, monkeypatch, question):
    calls = [tool("vessel_summary", vessel_id=18330)]
    assert replay(agent, monkeypatch, question, [calls], "1880")["status"] == "unverified"


def test_english_period_is_not_a_decimal(agent, monkeypatch):
    question = "Give me the point count for vessel 18330."
    out = replay(agent, monkeypatch, question, [[tool("vessel_summary", vessel_id=18330)]], "100")
    assert out["evidence"][0]["value"] == 1880


def test_wrong_stop_threshold_does_not_prove_default_count(agent, monkeypatch):
    q = "船18330在2020-11的停泊点数"
    call = tool("get_stop_points", vessel_id=18330, year=2020, month=11, threshold=2)
    assert replay(agent, monkeypatch, q, [[call]], "74")["status"] == "unverified"


def test_free_form_still_checks_pairs_and_marks_no_scalar_proof(agent, monkeypatch):
    question = "比较船18330在2020-11和船18331在2019-08的活动特点"
    pair = [summary(), summary(18331, 2019, 8)]
    out = replay(agent, monkeypatch, question, [pair], "自由分析")
    assert out["answer"] == "自由分析" and not out["evidence"]
    assert replay(agent, monkeypatch, question, [[summary()]], "缺少证据")["status"] == "unverified"


@pytest.mark.parametrize("question", [
    "船18330在2020-11的轨迹点是多少？",
    "船18330在2020-11是不是有75个轨迹点？",
    "Count the AIS records for vessel 18330 in 2020-11.",
])
def test_count_paraphrases(agent, monkeypatch, question):
    out = replay(agent, monkeypatch, question, [[summary()]], "75")
    assert out["evidence"][0]["value"] == 74 and "75" not in out["answer"]


def test_total_uses_each_requested_pair_once(agent, monkeypatch):
    question = "船18330在2020-11和船18331在2019-08合计有多少个轨迹点？"
    out = replay(agent, monkeypatch, question, [[summary(), summary(18331, 2019, 8)], [summary()]], "841")
    assert out["answer"].endswith("合计 840 个轨迹点。")
    assert [e["call"] for e in out["evidence"]] == [1, 2]


def test_three_pairs_and_repeated_subject(agent, monkeypatch):
    question = "船18330在2020-10、船18331在2019-08、船18330在2020-11各有多少条记录？"
    calls = [summary(), summary(18331, 2019, 8), summary(month=10)]
    out = replay(agent, monkeypatch, question, [calls], "有几条记录")
    assert [e["value"] for e in out["evidence"]] == [1806, 766, 74]
