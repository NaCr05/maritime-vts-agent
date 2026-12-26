from types import SimpleNamespace as NS

import numpy as np
import pytest

from src.document_loader import DocumentChunk, split_text
from src.rag_engine import RAGEngine
from src.vector_store import SimpleVectorStore


class DeterministicModel:
    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 2))


def build_store():
    store = SimpleVectorStore("fixture", model=DeterministicModel())
    store.build([
        DocumentChunk("vts.txt", 0, "VTS 船舶交通"),
        DocumentChunk("ais_knowledge/vessel_18330.txt", 0, "18330 航行", "ais_knowledge"),
        DocumentChunk("ais_knowledge/vessel_18330.txt", 1, "18330 续篇", "ais_knowledge"),
        DocumentChunk("ais_knowledge/vessel_18331.txt", 0, "18331 航行", "ais_knowledge"),
    ])
    return store


def test_chinese_ids_stable_order_and_strict_limit():
    store = build_store()
    assert len(store.retrieve("渔船18330的数据", 1)) == 1
    results = store.retrieve("比较渔船18331和18330的航速", 2)
    assert [c.text for _, c in results] == ["18331 航行", "18330 航行"]
    assert store.retrieve("船99999", 4) == []
    assert store.retrieve("2020年11月 VTS", 1)[0][1].doc_name == "vts.txt"
    assert store.retrieve("船18330", 0) == []
    assert not store.retrieve(" ", 2)


def test_unknown_or_uncovered_ship_cannot_fall_through_to_llm(monkeypatch):
    rag = RAGEngine(build_store())
    monkeypatch.setattr(rag, "_build_client", lambda: pytest.fail("no provider request expected"))
    for question, count in [("船99999", 1), ("船18330和18331", 1), ("船18330和99999", 4)]:
        result = rag.ask(question, top_k=count, vessel_ids=[18330, 18331])
        assert result["retrieval_mode"] == "insufficient"
        assert not result["sources"]
        assert "船" in result["answer"]


def test_lexical_and_stream_payload_match(monkeypatch):
    store = SimpleVectorStore("fixture", lexical=True)
    store.build([DocumentChunk("vts.txt", 0, "VTS 船舶交通"), DocumentChunk("ais.txt", 0, "自动识别系统")])
    rag = RAGEngine(store)
    monkeypatch.setattr(rag, "_build_client", lambda: None)
    result = rag.ask("什么是VTS", top_k=1)
    assert result["sources"][0]["doc_name"] == "vts.txt"
    assert not store.retrieve("xyz", 3)
    generator = rag.stream_ask("什么是VTS", top_k=1)
    assert next(generator) == result["answer"]
    with pytest.raises(StopIteration) as done:
        next(generator)
    assert done.value.value == result


def test_rag_handles_empty_provider_events_and_preserves_visible_answer(monkeypatch):
    rag = RAGEngine(build_store())
    client = NS(chat=NS(completions=NS(create=lambda **kw: iter([
        NS(choices=[]), NS(choices=[NS(delta=NS(content="OK"))])
    ]))))
    monkeypatch.setattr(rag, "_build_client", lambda: client)
    stream = rag.stream_ask("VTS")
    assert next(stream) == "OK"
    with pytest.raises(StopIteration) as done:
        next(stream)
    assert done.value.value["answer"] == "OK"


def test_split_does_not_emit_overlap_only_tail():
    assert split_text("1234567890", 6, 2) == ["123456", "567890"]
    assert split_text("12345", 6, 2) == ["12345"]


@pytest.mark.parametrize("size,overlap", [(4, 4), (5, -1), (0, 0)])
def test_invalid_overlap_is_rejected(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", size, overlap)


def test_provider_details_stay_local(monkeypatch):
    import src.rag_engine as module
    monkeypatch.setattr(module, "LLM_API_KEY", "fixture-secret-key")
    monkeypatch.setattr(module, "LLM_BASE_URL", "https://example.org/sensitive-path")
    def fail(**kwargs):
        raise RuntimeError("sensitive-provider-message")
    rag = RAGEngine(build_store())
    monkeypatch.setattr(rag, "_build_client", lambda: NS(chat=NS(completions=NS(create=fail))))
    assert "fixture" not in str(rag.llm_info())
    assert "sensitive" not in str(rag.llm_info())
    assert "sensitive" not in str(rag.ask("VTS"))
    assert "sensitive" not in "".join(rag.stream_ask("VTS"))


def test_current_csv_replaces_disk_snapshots_without_writing(tmp_path):
    from src.ais_loader import AISLoader
    from src.ais_query import AISQuery
    from src.document_loader import build_chunks

    directory = tmp_path / "ais_knowledge"
    directory.mkdir()
    old = directory / "vessel_18330.txt"
    old.write_text("过期数据", encoding="utf-8")
    (directory / "vessel_18331.txt").write_text("已移除的船", encoding="utf-8")
    (directory / "notes.txt").write_text("保留的笔记", encoding="utf-8")
    points = tmp_path / "track.csv"
    points.write_text("ship_id,lat,lon,sog,cog,time\n18330,1,1,2,0,2024-01-01\n"
                      "18332,1,1,3,0,2024-01-01\n", encoding="utf-8")
    query = AISQuery(AISLoader(tmp_path)).load()
    def refresh():
        chunks = build_chunks(tmp_path, [(directory, "ais_knowledge/")],
                              vessel_summaries=query.current_summaries())
        return {c.doc_name: c.text for c in chunks}
    docs = refresh()
    assert set(docs) == {"ais_knowledge/vessel_18330.txt", "ais_knowledge/vessel_18332.txt",
                         "ais_knowledge/notes.txt"}
    assert "数据点数：1 个" in docs["ais_knowledge/vessel_18330.txt"]
    with points.open("a", encoding="utf-8") as f:
        f.write("18330,1,1,5,0,2024-01-02\n")
    query.loader.load_all()
    assert "数据点数：2 个" in refresh()["ais_knowledge/vessel_18330.txt"]
    assert old.read_text(encoding="utf-8") == "过期数据"


def test_exact_lookup_never_embeds_vessel_documents():
    calls = []
    class Recorder(DeterministicModel):
        def encode(self, texts, **kwargs):
            calls.extend(texts)
            return super().encode(texts, **kwargs)

    store = SimpleVectorStore("fixture", model=Recorder())
    vessel = DocumentChunk("ais_knowledge/vessel_1.txt", 0, "船1")
    store.build([vessel])
    assert store.retrieve("船1") == [(1, vessel)]
    assert store.retrieve("海事") == []
    assert not calls
    store.build([vessel, DocumentChunk("doc.txt", 0, "概念")])
    assert store.retrieve("VTS")[0][1].text == "概念"
    assert calls == ["概念", "VTS"]


def test_full_history_is_not_monthly_evidence(monkeypatch):
    from src.agent_contract import requested_months
    assert not requested_months("2020-11-01 至 2021年1月3日")
    assert requested_months("2020-11 与 2021年1月") == {(2020, 11), (2021, 1)}
    rag = RAGEngine(build_store())
    monkeypatch.setattr(rag, "_build_client", lambda: pytest.fail("requires a scoped tool"))
    result = rag.ask("渔船18330在2020年11月的轨迹点数")
    assert result["retrieval_mode"] == "insufficient" and not result["sources"]
    assert "指定月份" in result["answer"]
