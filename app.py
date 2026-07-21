# -*- coding: utf-8 -*-
"""Streamlit 应用入口；业务逻辑位于 ui 和 rag 模块。"""

import streamlit as st

from rag.pipeline import RAGService
from ui.components import inject_styles, render_stats
from ui.pages import init_session, render_chat_page, render_evaluation_page, render_observability_page, render_sidebar

# 配置浏览器标签、图标和宽屏布局。
st.set_page_config(page_title="书问｜双方案 RAG 实验室", page_icon="📚", layout="wide")
# 注入全局页面样式。
inject_styles()


@st.cache_resource
def get_service() -> RAGService:
    """缓存双管线服务，避免每次页面刷新都重新打开本地向量库。"""
    # 创建并返回唯一服务实例。
    return RAGService()


# 获取缓存的 RAG 服务。
service = get_service()
# 初始化当前浏览器会话状态。
init_session()
# 渲染文件导入和知识库管理侧栏。
render_sidebar(service)
# 渲染两套索引的概览统计。
render_stats(service.stats())
# 创建主功能页签。
chat_tab, evaluation_tab, observability_tab = st.tabs(["问答对比", "评测中心", "日志与方案说明"])

# 渲染问答页签。
with chat_tab:
    render_chat_page(service)
# 渲染评测页签。
with evaluation_tab:
    render_evaluation_page()
# 渲染日志与方案说明页签。
with observability_tab:
    render_observability_page()
