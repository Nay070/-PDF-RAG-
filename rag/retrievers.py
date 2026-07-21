# -*- coding: utf-8 -*-
"""混合检索、融合、重排和上下文多样化。"""

from __future__ import annotations

import json
from pathlib import Path

import dashscope
import jieba
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from rag.models import RetrievalResult
from rag.observability import log_event


class LocalBM25Index:
    """在本地 JSON 中持久化中文 BM25 原料。"""

    def __init__(self, file_path: Path) -> None:
        # 记录索引原料的持久化位置。
        self.file_path = file_path
        # 初始化内存文档列表。
        self.documents: list[Document] = []
        # 初始化空 BM25 对象。
        self.index: BM25Okapi | None = None
        # 启动时尝试恢复已有索引。
        self.load()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """组合结巴词语和二元字串，以提高中医术语匹配能力。"""
        # 先执行中文分词。
        words = [word.strip() for word in jieba.lcut(text) if word.strip()]
        # 删除空白后生成连续二元字串。
        compact = "".join(text.split())
        bigrams = [compact[index : index + 2] for index in range(len(compact) - 1)]
        # 两类 token 同时用于 BM25 评分。
        return words + bigrams

    def load(self) -> None:
        """从 JSON 重建内存 BM25 索引。"""
        # 没有历史文件时保持空索引。
        if not self.file_path.exists():
            return
        try:
            # 读取持久化的文档正文和元数据。
            records = json.loads(self.file_path.read_text(encoding="utf-8"))
            # 还原 LangChain 文档对象。
            self.documents = [Document(page_content=item["page_content"], metadata=item["metadata"]) for item in records]
            # 用所有文档 token 建立 BM25 索引。
            self.index = BM25Okapi([self._tokenize(document.page_content) for document in self.documents]) if self.documents else None
        except (OSError, ValueError, KeyError) as error:
            # 损坏索引不应阻断向量检索。
            log_event("bm25_load_failed", error=str(error))

    def rebuild(self, documents: list[Document]) -> None:
        """用高级向量库全部片段重建 BM25 并写盘。"""
        # 替换内存文档列表。
        self.documents = documents
        # 基于最新片段重建词法索引。
        self.index = BM25Okapi([self._tokenize(document.page_content) for document in documents]) if documents else None
        # 序列化原料而非 BM25 对象，保证跨版本可恢复。
        records = [{"page_content": document.page_content, "metadata": document.metadata} for document in documents]
        # 写入 UTF-8 JSON 文件。
        self.file_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        # 记录重建规模。
        log_event("bm25_rebuilt", documents=len(documents))

    def search(self, question: str, limit: int) -> list[RetrievalResult]:
        """执行 BM25 查询并返回相对分数。"""
        # 空索引不能提供词法候选。
        if not self.index:
            return []
        # 计算每个文档对问题的 BM25 分数。
        scores = self.index.get_scores(self._tokenize(question))
        # 取分数最高的文档下标。
        indices = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)[:limit]
        # 用最高分归一化，便于 UI 显示。
        maximum = max((scores[index] for index in indices), default=1.0) or 1.0
        # 忽略零分文档并构建结果对象。
        return [RetrievalResult(self.documents[index], max(0.0, scores[index] / maximum)) for index in indices if scores[index] > 0]

    def clear(self) -> None:
        """清除内存索引和 JSON 原料。"""
        # 清空内存文档列表。
        self.documents = []
        # 清空 BM25 索引对象。
        self.index = None
        # 删除本方案的持久化索引文件。
        self.file_path.unlink(missing_ok=True)


def reciprocal_rank_fusion(dense_results: list[RetrievalResult], bm25_results: list[RetrievalResult], constant: int = 60) -> list[RetrievalResult]:
    """使用 RRF 融合 Dense 与 BM25 排名，避免直接比较不同分数尺度。"""
    # 保存去重后的文档对象。
    by_id: dict[str, RetrievalResult] = {}
    # 保存每个文档的 RRF 融合分数。
    fused_scores: dict[str, float] = {}
    # 分别遍历两份排序结果。
    for result_list in (dense_results, bm25_results):
        # 从一开始计算排名，符合 RRF 公式。
        for rank, result in enumerate(result_list, start=1):
            # 优先使用稳定 chunk_id，缺失时回退正文前缀。
            identity = result.document.metadata.get("chunk_id", result.document.page_content[:80])
            # 记录对应文档。
            by_id[identity] = result
            # 累加该排名来源的倒数分数。
            fused_scores[identity] = fused_scores.get(identity, 0.0) + 1 / (constant + rank)
    # 按融合分从高到低返回结果。
    return [RetrievalResult(by_id[identity].document, score) for identity, score in sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)]


def rerank_or_fallback(question: str, candidates: list[RetrievalResult], limit: int, api_key: str, model: str, enabled: bool) -> list[RetrievalResult]:
    """可选调用百炼重排；失败时自动使用融合排名。"""
    # 未启用或无候选时无需访问重排接口。
    if not enabled or not candidates:
        return candidates[:limit]
    try:
        # 设置本次 DashScope 调用的认证密钥。
        dashscope.api_key = api_key
        # 将候选正文传入重排模型。
        response = dashscope.TextReRank.call(model=model, query=question, documents=[item.document.page_content for item in candidates], top_n=min(limit, len(candidates)))
        # 非成功响应转为异常以走降级流程。
        if response.status_code != 200:
            raise RuntimeError(getattr(response, "message", "未知重排错误"))
        # 将重排返回的候选下标映射回原文档。
        results = [RetrievalResult(candidates[item["index"]].document, float(item["relevance_score"])) for item in response.output["results"]]
        # 记录成功调用的规模。
        log_event("rerank_complete", model=model, candidates=len(candidates), returned=len(results))
        # 返回重排结果。
        return results
    except Exception as error:
        # 记录错误，但不让可选重排阻断问答。
        log_event("rerank_fallback", error=str(error), candidates=len(candidates))
        # 回退到融合排序结果。
        return candidates[:limit]


def diversify_by_section(candidates: list[RetrievalResult], limit: int) -> list[RetrievalResult]:
    """同一章节最多保留两个片段，提升最终上下文覆盖面。"""
    # 保存最终多样化候选。
    selected: list[RetrievalResult] = []
    # 统计每个章节已经选入的片段数。
    section_counts: dict[str, int] = {}
    # 依照当前排名顺序遍历候选。
    for candidate in candidates:
        # 以章节路径作为去重粒度。
        section = candidate.document.metadata.get("breadcrumb", "")
        # 超过两个片段则跳过该章节的后续内容。
        if section_counts.get(section, 0) >= 2:
            continue
        # 将当前候选加入最终列表。
        selected.append(candidate)
        # 更新该章节计数。
        section_counts[section] = section_counts.get(section, 0) + 1
        # 达到目标数量后停止。
        if len(selected) >= limit:
            break
    # 返回覆盖更均衡的上下文候选。
    return selected
