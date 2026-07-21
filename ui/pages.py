# -*- coding: utf-8 -*-
"""Streamlit 页面功能：导入、问答、评测和日志。"""

import tempfile
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from rag.pipeline import RAGService
from rag_evaluation.metrics import build_comparison, run_evaluation
from ui.components import render_sources


def init_session() -> None:
    """初始化仅在浏览器会话中保存的聊天记录。"""
    # 首次访问时默认选中增强方案。
    if "active_profile" not in st.session_state:
        st.session_state.active_profile = "advanced"
    # 为两套方案分别保存聊天记录，避免来源证据相互混淆。
    if "messages_by_profile" not in st.session_state:
        st.session_state.messages_by_profile = {"baseline": [], "advanced": []}


def render_sidebar(service: RAGService) -> None:
    """渲染 PDF 导入区和带确认的清空操作。"""
    # 进入 Streamlit 侧栏容器。
    with st.sidebar:
        # 显示应用名称。
        st.markdown("## 📚 书问")
        # 显示产品说明。
        st.caption("双方案本地 RAG 实验室")
        # 分隔导入区和其他操作。
        st.divider()
        # 标记导入区域标题。
        st.markdown("#### 导入 PDF")
        # 接收一个或多个 PDF 文件。
        uploads = st.file_uploader("选择文件", type=["pdf"], accept_multiple_files=True, label_visibility="collapsed")
        # 允许选择需要同步建立的方案。
        profiles = st.multiselect("建立索引方案", ["baseline", "advanced"], default=["baseline", "advanced"])
        # 仅在文件和方案均存在时允许导入。
        if st.button("导入并建立索引", type="primary", use_container_width=True, disabled=not uploads or not profiles):
            # 两套方案共用密钥配置，因此检查基线即可。
            if not service.baseline.is_configured:
                st.error(f"缺少配置：{service.baseline.config_message}")
            else:
                # 逐个处理上传文件。
                for upload in uploads or []:
                    # 初始化临时路径以便 finally 安全清理。
                    temp_path: Path | None = None
                    try:
                        # 写入临时 PDF，供两套管线重复读取。
                        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_file:
                            temp_file.write(upload.getbuffer())
                            temp_path = Path(temp_file.name)
                        # 对用户选择的每个方案执行独立入库。
                        for profile in profiles:
                            with st.spinner(f"[{profile}] 正在建立《{upload.name}》索引…"):
                                _, message = service.get(profile).ingest(temp_path, upload.name)
                            st.success(message)
                    except Exception as error:
                        # 向用户展示可操作的导入错误。
                        st.error(f"《{upload.name}》导入失败：{error}")
                    finally:
                        # 删除浏览器上传产生的临时文件。
                        if temp_path:
                            temp_path.unlink(missing_ok=True)
                # 入库完成后刷新指标和书籍数量。
                st.rerun()
        # 说明索引隔离策略。
        st.caption("两套索引存入不同目录和集合，不会相互覆盖。")
        # 分隔危险操作。
        st.divider()
        # 选择要删除的单个方案。
        clear_profile = st.selectbox("要清空的方案", ["baseline", "advanced"])
        # 要求显式确认，避免误删本地知识库。
        confirmed = st.checkbox("确认删除该方案的全部资料")
        # 仅确认后允许删除。
        if st.button("清空选中方案", use_container_width=True, disabled=not confirmed):
            # 只清空用户选中的方案。
            service.get(clear_profile).clear()
            # 同时清空该方案的聊天，避免展示已删除资料的旧来源。
            st.session_state.messages_by_profile[clear_profile] = []
            # 刷新页面状态。
            st.rerun()


def render_chat_page(service: RAGService) -> None:
    """渲染可切换方案的聊天与来源展示。"""
    # 显示当前选中方案，便于用户确认按钮是否生效。
    selected_profile = st.session_state.active_profile
    st.caption(f"当前方案：{'增强方案（结构化解析 + 混合检索）' if selected_profile == 'advanced' else '原始基线（固定切块 + Dense 检索）'}")
    # 创建两个真正的切换按钮。
    advanced_column, baseline_column = st.columns(2)
    with advanced_column:
        # 选中增强方案时使用主按钮强调状态。
        if st.button("使用增强方案", type="primary" if selected_profile == "advanced" else "secondary", use_container_width=True):
            # 保存新的活动方案。
            st.session_state.active_profile = "advanced"
            # 立即刷新页面以显示增强方案独立对话。
            st.rerun()
    with baseline_column:
        # 选中基线方案时使用主按钮强调状态。
        if st.button("使用原始基线", type="primary" if selected_profile == "baseline" else "secondary", use_container_width=True):
            # 保存新的活动方案。
            st.session_state.active_profile = "baseline"
            # 立即刷新页面以显示基线方案独立对话。
            st.rerun()
    # 读取刷新后当前活动方案。
    profile = st.session_state.active_profile
    # 获取已选管线。
    pipeline = service.get(profile)
    # 提示缺少模型密钥。
    if not pipeline.is_configured:
        st.warning(f"请在 `.env` 配置：{pipeline.config_message}")
    # 提示尚未为当前方案建立索引。
    elif pipeline.document_count() == 0:
        st.info(f"{profile} 尚未建立索引。请在侧栏选择该方案并导入 PDF。")
    # 读取当前方案独立保存的聊天记录。
    messages = st.session_state.messages_by_profile[profile]
    # 重放当前方案已有消息。
    for message in messages:
        with st.chat_message(message["role"]):
            # 显示消息正文。
            st.markdown(message["content"])
            # 助手消息有来源时显示证据。
            if message["role"] == "assistant" and message.get("sources"):
                render_sources(message["sources"])
    # 读取用户的新问题。
    question = st.chat_input("基于《中医诊断学》提问，例如：真虚假实证如何鉴别？")
    # 没有新问题时结束当前渲染。
    if not question:
        return
    # 先写入并显示用户问题。
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    # 生成助手回答。
    with st.chat_message("assistant"):
        try:
            # 将历史字典转换为 LangChain 消息对象。
            history = [HumanMessage(content=item["content"]) if item["role"] == "user" else AIMessage(content=item["content"]) for item in messages[:-1]]
            # 显示检索与生成等待状态。
            with st.spinner(f"[{profile}] 正在检索并组织回答…"):
                answer = pipeline.ask(question, history)
            # 显示模型回答正文。
            st.markdown(answer.text)
            # 显示可追溯来源。
            render_sources(answer.sources)
            # 将回答和来源保存到当前会话。
            messages.append({"role": "assistant", "content": answer.text, "sources": answer.sources})
        except Exception as error:
            # 将异常展示给用户，便于排查配置或接口问题。
            st.error(str(error))


def render_evaluation_page() -> None:
    """渲染两套方案的检索评测和报告对比。"""
    # 显示评测功能标题。
    st.subheader("检索评测")
    # 解释评测的范围和调用成本。
    st.caption("指标：MRR@5、Recall@1/3/5 与平均检索耗时。运行会调用嵌入模型以编码查询。")
    # 创建两个并列运行按钮。
    left, right = st.columns(2)
    with left:
        # 运行基线方案评测。
        if st.button("运行 Baseline 评测", use_container_width=True):
            with st.spinner("正在评测 baseline…"):
                st.session_state.baseline_eval = run_evaluation("baseline")
    with right:
        # 运行增强方案评测。
        if st.button("运行 Advanced 评测", use_container_width=True):
            with st.spinner("正在评测 advanced…"):
                st.session_state.advanced_eval = run_evaluation("advanced")
    # 读取两份结果并生成差异报告。
    if st.button("生成对比报告"):
        try:
            st.session_state.comparison = build_comparison()
        except FileNotFoundError as error:
            st.warning(str(error))
    # 结果存在时渲染四列对比表。
    if "comparison" in st.session_state:
        report = st.session_state.comparison["comparison"]
        st.table({"指标": list(report), "Baseline": [item["baseline"] for item in report.values()], "Advanced": [item["advanced"] for item in report.values()], "变化": [item["delta"] for item in report.values()]})


def render_observability_page() -> None:
    """渲染方案差异和最近日志。"""
    # 显示页面标题。
    st.subheader("方案与日志")
    # 以表格解释两套方案的功能差异。
    st.markdown("""| 项目 | Baseline | Advanced |
|---|---|---|
| 解析 | PyPDFLoader 按页文本 | PyMuPDF 版面顺序 + 标题路径 |
| 切块 | 900 字、150 字重叠 | 560 字语义子块、90 字重叠 |
| 召回 | Dense 向量 Top-K | Dense + BM25 + RRF 融合 |
| 重排 | 无 | 可通过 `RERANK_ENABLED=true` 启用 qwen3-rerank |
| 上下文 | 原始片段 | 标题面包屑 + 多样化片段 |
""")
    # 定位本地滚动日志文件。
    log_path = Path("logs/rag.log")
    # 有日志时仅显示最近 40 行。
    if log_path.exists():
        st.code("\n".join(log_path.read_text(encoding="utf-8").splitlines()[-40:]), language="json")
    else:
        # 没有日志时说明产生时机。
        st.caption("暂无日志。导入或提问后会在 logs/rag.log 生成。")
