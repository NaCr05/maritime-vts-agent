import streamlit as st


def render_rag_page(rag_engine, top_k, registry, render_sources):
    st.subheader("海事知识库问答")
    st.info(
        "可询问海事概念或输入船号查看当前 CSV 的全期摘要。"
        "按月统计、比较与轨迹回放请使用「AIS 轨迹分析」。"
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    history_start = st.session_state.get("history_start", 0)
    for index, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
        if index + 1 == history_start:
            st.caption("数据已重新加载。上方为历史回答，不参与后续问答。")

    if prompt := st.chat_input("请输入你的问题"):
        history = st.session_state.messages[history_start:]
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if rag_engine.has_llm():
                with st.spinner("正在检索知识库并生成回答..."):
                    # 流式调用：把生成器塞给 st.write_stream
                    result_holder: dict = {}
                    generator = rag_engine.stream_ask(
                        prompt,
                        top_k=top_k,
                        chat_history=history,
                        vessel_ids=[m["vessel_id"] for m in registry],
                    )

                    # 包装生成器以便拿到最终结果（含 sources）
                    def gen_wrapper():
                        try:
                            while True:
                                chunk = next(generator)
                                yield chunk
                        except StopIteration as e:
                            result_holder["result"] = e.value or {}

                    output_text = st.write_stream(gen_wrapper())
                    result = result_holder.get(
                        "result", {"sources": [], "retrieval_mode": "general"}
                    )
            else:
                with st.spinner("正在检索知识库..."):
                    result = rag_engine.ask(
                        prompt,
                        top_k=top_k,
                        chat_history=history,
                        vessel_ids=[m["vessel_id"] for m in registry],
                    )
                st.markdown(result["answer"])
                output_text = result["answer"]

            render_sources(
                result.get("sources", []),
                result.get("retrieval_mode", "rag"),
            )

        st.session_state.messages.append(
            {"role": "assistant", "content": output_text}
        )

    if st.session_state.messages and st.button("清空对话", type="secondary"):
        st.session_state.messages = []
        st.session_state.history_start = 0
        st.rerun()
