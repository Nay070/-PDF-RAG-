# -*- coding: utf-8 -*-
"""RAG 模块之间传递的纯数据对象。"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document


@dataclass(frozen=True)
class RetrievalResult:
    """表示一个检索片段及其归一化相关度。"""

    document: Document
    score: float


@dataclass(frozen=True)
class Source:
    """表示展示给用户的可追溯证据。"""

    filename: str
    pdf_page: int
    score: float
    excerpt: str
    breadcrumb: str = ""


@dataclass(frozen=True)
class Answer:
    """表示模型回答和对应的教材来源。"""

    text: str
    sources: list[Source]
    profile: str
