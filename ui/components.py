# -*- coding: utf-8 -*-
"""可复用的 Streamlit 视觉组件。"""

import streamlit as st

from rag.models import Source


def inject_styles() -> None:
    """注入全局页面、卡片和证据区域样式。"""
    # 将 CSS 写入当前 Streamlit 页面。
    st.markdown("""<style>
    /* 使用淡色径向渐变营造专注而不压迫的工作台背景。 */
    .stApp { background: radial-gradient(circle at 8% 0%, #EEF2FF 0, transparent 28rem), radial-gradient(circle at 92% 12%, #E0F2FE 0, transparent 30rem), #F8FAFC; }
    /* 限制内容宽度并增加底部留白，避免聊天区域过于拥挤。 */
    .block-container { max-width: 1240px; padding-top: 2.2rem; padding-bottom: 4rem; }
    /* 侧栏使用深蓝渐变，与正文区域形成清晰层级。 */
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #111827 0%, #172554 100%); border-right: 1px solid rgba(255,255,255,.08); }
    /* 侧栏内所有基础文字保持足够亮度。 */
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"], [data-testid="stSidebar"] label, [data-testid="stSidebar"] small { color: #E5E7EB !important; }
    /* 主内容区统一使用深色前景，覆盖深色主题遗留的浅色文字。 */
    [data-testid="stMain"] [data-testid="stMarkdownContainer"],
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] td,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] th,
    [data-testid="stMain"] [data-testid="stCaptionContainer"],
    [data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3 { color:#1E293B !important; }
    /* 让普通 Markdown 表格拥有独立的白色底、边框和深色单元格文字。 */
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] table { background:#FFFFFF; border:1px solid #E2E8F0; border-collapse:separate; border-spacing:0; border-radius:12px; overflow:hidden; }
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] th { background:#EEF2FF; color:#3730A3 !important; font-weight:800; }
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] td, [data-testid="stMain"] [data-testid="stMarkdownContainer"] th { border-color:#E2E8F0; padding:.65rem .8rem; }
    /* 英雄区使用更丰富的渐变和阴影强调应用入口。 */
    .hero { position: relative; overflow: hidden; padding: 1.7rem 1.9rem; border-radius: 22px; color: #FFF; background: linear-gradient(120deg,#0F172A 0%,#1E3A8A 54%,#6366F1 100%); box-shadow: 0 18px 44px rgba(30,58,138,.24); margin-bottom:1.45rem; }
    /* 添加半透明光晕增加视觉纵深。 */
    .hero::after { content:""; position:absolute; width:18rem; height:18rem; border-radius:50%; background:rgba(255,255,255,.1); right:-6rem; top:-9rem; }
    /* 放大主标题并压缩字距。 */
    .hero h1 { position:relative; margin:.25rem 0 .45rem; font-size:2.15rem; letter-spacing:-.055em; line-height:1.15; }
    /* 设定英雄区说明文字的可读性。 */
    .hero p { position:relative; margin:0; max-width:46rem; opacity:.86; font-size:.98rem; line-height:1.7; }
    /* 定义英雄区的英文眉题样式。 */
    .eyebrow { position:relative; color:#C7D2FE; font-size:.72rem; font-weight:800; letter-spacing:.13em; }
    /* 英雄区是深色背景，显式恢复白色文字以区别于主内容区。 */
    .hero, .hero h1, .hero p { color:#FFFFFF !important; }
    .hero .eyebrow { color:#C7D2FE !important; }
    /* 指标卡片使用半透明白、圆角和轻阴影。 */
    .metric-card { min-height:94px; background:rgba(255,255,255,.86); border:1px solid rgba(255,255,255,.86); border-radius:16px; padding:1rem 1.05rem; box-shadow:0 8px 20px rgba(15,23,42,.06); backdrop-filter:blur(12px); transition:transform .18s ease, box-shadow .18s ease; }
    /* 鼠标悬停时抬升卡片以提示可交互感。 */
    .metric-card:hover { transform:translateY(-2px); box-shadow:0 13px 26px rgba(30,64,175,.12); }
    /* 弱化指标标签。 */
    .metric-label { color:#64748B; font-size:.78rem; font-weight:600; }
    /* 强化指标数字。 */
    .metric-value { color:#0F172A; font-size:1.55rem; font-weight:800; margin-top:.2rem; letter-spacing:-.04em; }
    /* 来源卡片突出页码和章节路径。 */
    .source-card { background:linear-gradient(90deg,#F8FAFC,#FFFFFF); border:1px solid #E2E8F0; border-left:4px solid #6366F1; border-radius:12px; padding:.8rem .95rem; margin:.65rem 0; color:#334155; line-height:1.65; box-shadow:0 3px 9px rgba(15,23,42,.035); }
    /* 来源元信息使用靛蓝色，方便快速扫读。 */
    .source-meta { color:#4338CA; font-size:.79rem; font-weight:750; margin-bottom:.4rem; }
    /* 统一主按钮的圆角、渐变和悬停状态。 */
    .stButton > button { border-radius:10px; border:1px solid #D8B4FE; font-weight:700; transition:all .18s ease; }
    .stButton > button[kind="primary"] { color:#FFF; border:0; background:linear-gradient(100deg,#4F46E5,#7C3AED); box-shadow:0 7px 16px rgba(79,70,229,.25); }
    .stButton > button:hover { transform:translateY(-1px); border-color:#818CF8; }
    /* 统一标签页外观，并移除主题自带的透明底色。 */
    .stTabs [data-baseweb="tab-list"] { gap:.55rem; padding:.25rem; border:1px solid #E2E8F0; border-radius:13px; background:rgba(255,255,255,.72); }
    /* 仅设置标签按钮自身的尺寸与未选中前景色，避免覆盖内部文本布局。 */
    .stTabs [role="tab"] { height:43px; padding:0 1rem; border-radius:9px; font-weight:750 !important; color:#475569 !important; background:transparent !important; }
    /* 标签内部所有文字继承明确的深灰色，不设置背景和尺寸。 */
    .stTabs [role="tab"] *, .stTabs [role="tab"] p { color:#475569 !important; background:transparent !important; }
    /* 选中态只对按钮本身设置浅靛蓝背景。 */
    .stTabs [role="tab"][aria-selected="true"] { color:#3730A3 !important; background:#E0E7FF !important; }
    /* 选中标签的内部文字保持深靛蓝，确保在浅色背景上可见。 */
    .stTabs [role="tab"][aria-selected="true"] *, .stTabs [role="tab"][aria-selected="true"] p { color:#3730A3 !important; background:transparent !important; }
    /* 隐藏默认下划线，避免与胶囊式标签的视觉风格冲突。 */
    .stTabs [data-baseweb="tab-highlight"] { background:transparent !important; }
    /* 美化聊天输入框，使其从背景中明显分离。 */
    [data-testid="stChatInput"] { border:1px solid #CBD5E1; border-radius:14px; background:#FFF; box-shadow:0 8px 22px rgba(15,23,42,.08); }
    /* 固定聊天卡片背景，避免深色主题令回复区域变为透明。 */
    [data-testid="stChatMessage"] { background:rgba(255,255,255,.92) !important; border:1px solid #E2E8F0; border-radius:16px; margin:.7rem 0; box-shadow:0 5px 16px rgba(15,23,42,.045); }
    /* 强制聊天正文使用深色，覆盖浏览器或 Streamlit 主题的白色前景色。 */
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h1,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h2,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h3 { color:#111827 !important; }
    /* 保证回答内的行内代码也具有足够对比度。 */
    [data-testid="stChatMessage"] code { color:#312E81 !important; background:#EEF2FF !important; }
    </style>""", unsafe_allow_html=True)


def render_stats(stats: dict[str, dict[str, object]]) -> None:
    """展示双方案的索引规模。"""
    # 渲染页面顶部介绍区。
    st.markdown("""<section class="hero"><div class="eyebrow">LOCAL RAG BENCHMARK WORKSPACE</div><h1>中医诊断学 · 双方案对比</h1><p>基线方案保留固定切块；增强方案加入结构化解析、混合检索与可选重排。每次回答都可回溯到教材页码。</p></section>""", unsafe_allow_html=True)
    # 创建四个并列指标栏。
    columns = st.columns(4)
    # 定义每个指标的标题和值。
    items = [("Baseline 片段", stats["baseline"]["chunks"]), ("Advanced 片段", stats["advanced"]["chunks"]), ("Baseline 书籍", len(stats["baseline"]["books"])), ("Advanced 书籍", len(stats["advanced"]["books"]))]
    # 逐栏渲染指标卡片。
    for column, (label, value) in zip(columns, items):
        with column:
            # 使用统一 CSS 类输出卡片内容。
            st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)


def render_sources(sources: list[Source]) -> None:
    """展示回答所依据的文件、页码、章节和摘要。"""
    # 用折叠区避免长来源内容挤占聊天界面。
    with st.expander(f"检索依据 · {len(sources)} 个片段"):
        # 逐条渲染来源卡片。
        for source in sources:
            # 有章节路径时附加到来源头部。
            trail = f"｜{source.breadcrumb}" if source.breadcrumb else ""
            # 输出安全的来源信息和片段摘要。
            st.markdown(f'<div class="source-card"><div class="source-meta">{source.filename}｜PDF 第 {source.pdf_page} 页{trail}｜相关度 {source.score:.0%}</div>{source.excerpt}</div>', unsafe_allow_html=True)
