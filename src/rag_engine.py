from typing import Dict, Any, List, Optional, Generator

from openai import OpenAI

from src.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from src.prompts import SYSTEM_PROMPT, RAG_USER_TEMPLATE, GENERAL_USER_TEMPLATE
from src.agent_contract import requested_months
from src.vector_store import SimpleVectorStore, requested_vessels


class RAGEngine:
    # 相似度阈值：低于此值时，认为知识库无相关内容，退回大模型自身知识
    # 0.35 适配 paraphrase-multilingual-MiniLM-L12-v2 对中英文语义的常见分数区间（通常 0.35–0.75）
    RETRIEVAL_THRESHOLD = 0.35

    # 知识库核心关键词：当用户问题包含其中任一关键词时，
    # 强制走 RAG 路径（即使最高相似度未达阈值）。
    # 解决 paraphrase-multilingual-MiniLM-L12-v2 对短查询打分偏低的问题。
    KB_KEYWORDS = frozenset([
        "VTS", "vts", "船舶交通",
        "AIS", "ais", "自动识别",
        "IMO", "imo", "国际海事",
        "IALA", "iala",
        "VTMS", "vtms", "VTMIS", "vtmis",
        "VHF", "vhf", "雷达", "radar",
        "CCTV",
        "ECDIS", "ecdis",
        "LRIT", "lrit",
        "COLREG", "colreg", "避碰规则", "避碰",
        "MMSI", "mmsi",
        "静态", "动态", "航速", "航向", "船位",
        "异常", "静默", "偏航", "侵入", "关闭",
        "风险", "事故", "碰撞", "搁浅", "失控",
        "风险规则", "异常行为",
        "港口", "航道", "锚地", "禁航", "安全区",
        "主管机关", "VTS 区域", "VTS 中心",
        "海事", "航运", "船舶",
        # 常见船只问法
        "渔船", "货船", "油船", "客船", "拖轮", "散货船", "集装箱船",
        "是什么样的", "概况", "摘要", "航行记录",
        "数据点", "航速统计", "活动范围", "停泊",
        "航行时长", "总航程", "航向", "经纬度", "航行摘要",
        "渔船", "船只",
    ])

    @classmethod
    def _has_kb_keyword(cls, text: str) -> bool:
        """检查问题文本是否包含知识库核心关键词。"""
        if not text:
            return False
        for kw in cls.KB_KEYWORDS:
            if kw in text:
                return True
        return False

    def __init__(self, vector_store: SimpleVectorStore):
        self.vector_store = vector_store
        self._client: Optional[OpenAI] = None

    def _build_context(self, retrieved_results) -> str:
        """
        将检索到的文档片段拼接成上下文。
        """
        context_parts = []

        for rank, (score, chunk) in enumerate(retrieved_results, start=1):
            context_parts.append(
                f"[片段 {rank} | 来源: {chunk.doc_name} | chunk_id: {chunk.chunk_id} | 相似度: {score:.3f}]\n"
                f"{chunk.text}"
            )

        return "\n\n".join(context_parts)

    def _fallback_answer(self, question: str, context: str) -> str:
        """
        如果没有配置大模型 API Key，就返回一个本地 fallback 结果。
        这样项目即使没有 API Key，也能展示 RAG 检索效果。
        """
        return (
            "当前未配置 LLM_API_KEY，因此仅展示知识库检索结果。\n\n"
            f"【用户问题】\n{question}\n\n"
            f"【检索到的相关知识片段】\n{context}\n\n"
            "你可以配置 .env 文件中的 LLM_API_KEY，让系统调用大模型生成自然语言回答。"
        )

    def _build_client(self) -> Optional[OpenAI]:
        """
        根据配置构建 OpenAI 客户端；未配置 API Key 时返回 None。
        客户端实例被缓存，避免每次调用都重新建立连接。
        """
        if not LLM_API_KEY:
            return None

        if self._client is not None:
            return self._client

        client_kwargs = {"api_key": LLM_API_KEY, "timeout": 45, "max_retries": 1}
        if LLM_BASE_URL:
            client_kwargs["base_url"] = LLM_BASE_URL
        self._client = OpenAI(**client_kwargs)
        return self._client

    @staticmethod
    def is_llm_available() -> bool:
        """静态方法：判断当前是否配置了可用的 LLM。"""
        return bool(LLM_API_KEY)

    @staticmethod
    def llm_info() -> dict:
        """返回当前 LLM 配置信息，供前端展示。"""
        return {
            "available": bool(LLM_API_KEY),
            "model": LLM_MODEL,
            "base_url": "自定义服务" if LLM_BASE_URL else "OpenAI",
            "api_key_preview": "已配置" if LLM_API_KEY else "未配置",
        }

    def get_llm_info(self) -> dict:
        """实例方法版本：与静态方法等价，但走实例属性查找，
        可避免 Streamlit 多进程/类对象缓存带来的 AttributeError。"""
        return self.llm_info()

    def has_llm(self) -> bool:
        """实例方法版本。"""
        return self.is_llm_available()

    def _classify_retrieval_quality(
        self, retrieved_results: List[tuple], question: str = "",
        vessel_ids: Optional[List[int]] = None
    ) -> tuple[str, Optional[str]]:
        ids = requested_vessels(question, vessel_ids or ())
        if ids:
            indexed = {chunk.doc_name for _, chunk in retrieved_results}
            if any((vessel_ids is not None and vid not in vessel_ids)
                   or f"ais_knowledge/vessel_{vid}.txt" not in indexed for vid in ids):
                return "insufficient", None
            return "rag", self._build_context(retrieved_results)
        if retrieved_results and (
            self._has_kb_keyword(question) or retrieved_results[0][0] >= self.RETRIEVAL_THRESHOLD
        ):
            return "rag", self._build_context(retrieved_results)
        return "general", None

    def _format_sources(self, retrieved_results) -> List[Dict[str, Any]]:
        """
        将检索结果整理成前端容易展示的格式。
        """
        sources = []

        for score, chunk in retrieved_results:
            sources.append(
                {
                    "score": round(score, 3),
                    "doc_name": chunk.doc_name,
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "source_type": chunk.source_type,
                }
            )

        return sources

    def _build_messages(
        self,
        question: str,
        mode: str,
        context: Optional[str],
        chat_history: Optional[List[Dict[str, str]]],
    ) -> List[Dict[str, str]]:
        """构建发送给 LLM 的 messages 列表。"""
        messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if chat_history:
            messages.extend(
                {"role": m["role"], "content": m["content"][:4000]}
                for m in chat_history[-8:]
                if m.get("role") in {"user", "assistant"} and isinstance(m.get("content"), str)
            )

        if mode == "rag":
            user_prompt = RAG_USER_TEMPLATE.format(
                context=context, question=question
            )
        else:
            user_prompt = GENERAL_USER_TEMPLATE.format(question=question)

        messages.append({"role": "user", "content": user_prompt})
        return messages

    def ask(self, question: str, top_k: int = 4, chat_history=None, vessel_ids=None) -> dict:
        return self._respond(question, top_k, chat_history, vessel_ids, stream=False)

    def stream_ask(
        self, question: str, top_k: int = 4, chat_history=None, vessel_ids=None,
    ) -> Generator[str, None, Dict[str, Any]]:
        return self._generate(question, top_k, chat_history, vessel_ids, stream=True)

    def _respond(self, question, top_k, chat_history, vessel_ids, stream):
        result = self._generate(question, top_k, chat_history, vessel_ids, stream)
        while True:
            try:
                next(result)
            except StopIteration as done:
                return done.value

    def _generate(self, question, top_k, chat_history, vessel_ids, stream):
        if requested_months(question) and requested_vessels(question, vessel_ids or ()):
            answer = "船只摘要覆盖全部观测期。请在「AIS 轨迹分析」中查询指定月份或查看月度报告。"
            yield answer
            return {"answer": answer, "sources": [], "retrieval_mode": "insufficient"}
        hits = self.vector_store.retrieve(question, top_k=top_k)
        mode, context = self._classify_retrieval_quality(hits, question, vessel_ids)
        sources = self._format_sources(hits) if mode == "rag" else []
        parts = []
        try:
            if mode == "insufficient":
                parts.append("没有覆盖所查船号的完整资料。请核对船号、增大 top_k 或使用 AIS 轨迹分析。")
                yield parts[-1]
            elif (client := self._build_client()) is None:
                parts.append(self._fallback_answer(question, context) if context else
                             "未匹配到本地资料，当前未配置 LLM_API_KEY，无法生成回答。")
                if not context:
                    mode = "insufficient"
                yield parts[-1]
            else:
                messages = self._build_messages(question, mode, context, chat_history)
                response = client.chat.completions.create(
                    model=LLM_MODEL, messages=messages, temperature=0.2, stream=stream,
                )
                tokens = ((event.choices[0].delta.content for event in response if event.choices)
                          if stream else (response.choices[0].message.content,))
                for token in tokens:
                    if not token:
                        continue
                    if not parts and mode == "general":
                        parts.append("以下回答来自模型通用知识，未引用本地资料。\n\n")
                        yield parts[-1]
                    parts.append(token)
                    yield token
                if not "".join(parts).strip():
                    raise ValueError("empty completion")
        except Exception:
            mode = "error"
            parts.append("\n\n模型请求未完成，请勿依赖不完整的回答。请检查网络和模型配置。")
            yield parts[-1]
        return {"answer": "".join(parts), "sources": sources, "retrieval_mode": mode}
