"""Exercise navigation and real monthly export callbacks through Streamlit."""
from io import BytesIO
from pathlib import Path
import os

import pandas as pd
import pytest
from docx import Document
from pypdf import PdfReader
from streamlit.testing.v1 import AppTest

SCRIPT = Path(__file__).with_name('smoke_app.py')


def start_page(section=None, direct=False):
    app = AppTest.from_file(str(SCRIPT), default_timeout=45)
    if section:
        app.session_state['main_nav'] = 'AIS 轨迹分析'
        app.session_state['ais_analysis_nav'] = section
    app.session_state['test_report_direct'] = direct
    app.run()
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    return app


def test_rag_navigation_and_no_key_answer():
    app = start_page()
    assert any(h.value == '海事知识库问答' for h in app.subheader)
    assert len(app.chat_input) == 1
    app.chat_input[0].set_value('什么是 VTS？').run()
    assert not app.exception
    messages = app.session_state['messages']
    assert [m['role'] for m in messages] == ['user', 'assistant']
    assert messages[-1]['content']
    assert any('知识库检索路径' in item.value for item in app.success)


@pytest.mark.parametrize('section,widget_key', [
    ('📄 月度报告', 'monthly_report_month'),
    ('🛡️ 地理围栏', 'fence_zone_select'),
])
def test_analysis_navigation(section, widget_key):
    app = start_page(section)
    if section == '📄 月度报告':
        assert app.selectbox(widget_key).options
        assert app.button('generate_monthly_report')
    else:
        assert any('围栏' in item.value for item in app.markdown)
        assert len(app.multiselect) > 0


@pytest.mark.parametrize('direct', [True, False], ids=['injected-callbacks', 'full-navigation'])
def test_monthly_generation_and_all_downloads(direct):
    app = start_page('📄 月度报告', direct=direct)
    # Use the largest real month, and verify that other months are excluded.
    if direct:
        from src.ais_query import AISQuery
        data = AISQuery().df
    else:
        data = app.session_state['ais_data']
    month = data['time'].dt.strftime('%Y-%m').value_counts().index[0]
    app.selectbox('monthly_report_month').select(month).run()
    app.button('generate_monthly_report').click().run()
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    payload = app.session_state['monthly_report_payload']
    expected = data[data['time'].dt.strftime('%Y-%m') == month]
    pd.testing.assert_frame_equal(payload['month_df'], expected)
    assert payload['monthly_vessels']['轨迹点数'].sum() == len(expected)
    assert payload['monthly_vessels']['船 ID'].nunique() == expected['vessel_id'].nunique()
    assert payload['anomalies'] is not None
    assert payload['violations'] is not None
    downloads = app.session_state['test_downloads']
    assert set(downloads) == {
        'download_monthly_report_md', 'download_monthly_report_docx', 'download_monthly_report_pdf',
    }
    assert downloads['download_monthly_report_md'].decode('utf-8-sig') == payload['text']
    doc = Document(BytesIO(downloads['download_monthly_report_docx']))
    assert month in doc.paragraphs[0].text
    assert len(doc.tables) >= 4
    pdf = PdfReader(BytesIO(downloads['download_monthly_report_pdf']))
    assert len(pdf.pages) >= 1
    assert month in ''.join(page.extract_text() for page in pdf.pages)
    # A rerun retains the generated report and its downloads.
    app.run()
    assert not app.exception and app.session_state['monthly_report_payload']['text'] == payload['text']
    output = os.environ.get('VTS_TEST_OUTPUT_DIR')
    if output and not direct:
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        for suffix in ['md', 'docx', 'pdf']:
            (folder / f'monthly-report.{suffix}').write_bytes(downloads[f'download_monthly_report_{suffix}'])


def test_no_key_agent_explains_configuration_without_fake_fallback():
    app = start_page('自然语言查询')
    warnings = '\n'.join(item.value for item in app.warning)
    assert 'LLM_API_KEY' in warnings
    assert '已使用关键词' not in warnings
    app.button('nl_ex_2').click().run()
    assert not app.exception
    text = '\n'.join(item.value for item in app.markdown)
    assert 'LLM_API_KEY' in text
    assert 'DEEPSEEK_API_KEY' not in text


def test_replay_cross_month_and_empty_filter():
    app = start_page('单船轨迹回放')
    app.selectbox('replay_month').select('2020-11').run()
    assert not app.exception and not app.error
    assert next(m.value for m in app.metric if m.label == '数据点数') == '74'
    assert any(m.value.endswith('/ 74') for m in app.metric if m.label == '已回放点数')
    app.selectbox('replay_stop_ratio').select('锚泊待命 (≥50%)').run()
    assert not app.exception and not app.error
    assert not any(m.label == '数据点数' for m in app.metric)


def test_multi_tool_replay_and_manual_selection():
    app = start_page("Agentic RL 回放")
    app.radio("rl_environment").set_value("多工具决策").run()
    assert not app.exception and not app.error
    assert any("0.94" in item.value for item in app.success)
    app.toggle("multi_compare").set_value(True).run()
    comparison = next(df.value for df in app.dataframe if "查询顺序" in df.value.columns)
    assert len(comparison) == 6 and "Fitted Q" in set(comparison["策略"])
    app.slider("multi_step_anomaly_18393 · 2019-09_3_近邻重规划").set_value(0).run()
    assert any("下一步查询" in item.value for item in app.info)
    assert not any("0.94" in item.value for item in app.success)
    assert not any("查询顺序" in df.value.columns for df in app.dataframe)
    app.selectbox("multi_mode").select("Fitted Q").run()
    assert any("证据不足" in item.value for item in app.info)
    app.selectbox("multi_task").select("航次判断").run()
    assert any("0.94" in item.value for item in app.success)
    app.selectbox("multi_task").select("双船比较").run()
    assert any("18410" in item.value and "18422" in item.value for item in app.caption)
    app.selectbox("multi_task").select("冲突核验").run()
    assert any("两份都错" in item.value for item in app.success)
    app.selectbox("multi_mode").select("手动选工具").run()
    def latest():
        return [s for s in app.selectbox if str(s.key).startswith("multi_action_")][-1]
    latest().select("航次覆盖点 · 第 1 段明细　消耗 1").run()
    latest().select("航次覆盖点 · 第 2 段明细　消耗 1").run()
    assert not any("整月明细" in opt for opt in latest().options)
    latest().select("低速点 · 分段计数　消耗 1").run()
    assert not app.exception and not app.error
    assert any("两份都错" in item.value for item in app.success)
    app.radio("rl_environment").set_value("低速占比选段").run()
    assert not app.exception and app.selectbox("rl_case").value == "18335 · 2019-04"


def test_offline_policy_replay_and_manual_queries():
    app = start_page("Agentic RL 回放")
    assert any("216" in item.value and "211" in item.value for item in app.success)
    app.slider("rl_step_18335 · 2019-04_3_Fitted Q").set_value(0).run()
    assert not any("216" in item.value for item in app.success)
    assert any("下一步" in item.value for item in app.info)
    app.selectbox("rl_mode").select("按时间顺序").run()
    assert any("202 至 287" in item.value for item in app.info)
    app.selectbox("rl_case").select("18334 · 2017-12").run()
    app.selectbox("rl_budget").select(2).run()
    assert any("328 至 1547" in item.value for item in app.info)
    app.selectbox("rl_mode").select("手动选段").run()
    app.multiselect("rl_manual_2").set_value([3, 5]).run()
    assert any("1513" in item.value and "不足一半" in item.value for item in app.success)
    for label in ("近邻一次规划", "近邻重规划", "监督式排序", "表格 Q-learning"):
        app.selectbox("rl_mode").select(label).run()
        assert not app.exception and not app.error
    assert "messages" not in app.session_state or not app.session_state["messages"]


def test_options_invalidate_stale_report():
    app = start_page('📄 月度报告', direct=True)
    app.button('generate_monthly_report').click().run()
    assert app.session_state['monthly_report_payload']
    app.checkbox('monthly_report_anomaly').uncheck().run()
    assert not app.exception and app.session_state['monthly_report_payload'] is None
    assert not app.get('download_button')


def test_empty_fence_is_not_reported_as_safe():
    app = start_page('🛡️ 地理围栏')
    app.button('fence_run').click().run()
    assert any('选择至少一个区域' in item.value for item in app.warning)
    assert not any('未发现进入' in item.value for item in app.success)
    first = app.multiselect('fence_zone_select').options[0]
    app.multiselect('fence_zone_select').select(first).run()
    app.button('fence_run').click().run()
    assert not app.exception and not app.error
    assert app.session_state['fence_violations'] is not None


@pytest.mark.parametrize("section,action", [
    ("🗺️ 轨迹地图可视化", None),
    ("🧭 航次识别", "run_voyage_segmentation"),
    ("多船联合分析", None),
    ("⚓ 停泊点分布", None),
    ("⚓ 锚地聚类", "run_anchor_cluster"),
    ("🏆 航行排行榜", None),
    ("🤒 航速异常检测", "run_anomaly_btn"),
])
def test_analysis_sections(section, action):
    app = start_page(section)
    if action:
        app.button(action).click().run()
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    if action == "run_anchor_cluster":
        assert len(app.session_state["anchor_cluster_points"]) == 30246
        app.slider("anchor_stop_threshold").set_value(0.7).run()
        assert app.session_state["anchor_cluster_points"] is None
    if action == "run_voyage_segmentation":
        assert not app.session_state["voyage_segments"].empty
        app.slider("voyage_min_stop_hours").set_value(4.5).run()
        assert app.session_state["voyage_segments"] is None
    assert not app.exception


@pytest.mark.parametrize("tab", ["船舶风险研判", "📊 渔场热力图", "Demo 说明"])
def test_remaining_main_tabs(tab):
    app = AppTest.from_file(str(SCRIPT), default_timeout=45)
    app.session_state["main_nav"] = tab
    app.run()
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]


def test_reload_marks_old_messages_and_clears_previous_context():
    app = start_page()
    app.chat_input[0].set_value("船18330的摘要").run()
    assert "1880" in app.session_state["messages"][-1]["content"]
    next(btn for btn in app.button if btn.label == "重新加载 CSV 和知识库").click().run()
    assert not app.exception and app.session_state["history_start"] == 2
    assert any("历史回答" in item.value for item in app.caption)
    app.chat_input[0].set_value("船18330在2020-11的摘要").run()
    assert "指定月份" in app.session_state["messages"][-1]["content"]
    next(btn for btn in app.button if btn.label == "清空对话").click().run()
    assert not app.exception and not app.session_state["messages"]
    assert app.session_state["history_start"] == 0
