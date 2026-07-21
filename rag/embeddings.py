# -*- coding: utf-8 -*-
"""百炼 text-embedding-v4 的 LangChain 嵌入适配器。"""

from __future__ import annotations

import dashscope
from langchain_core.embeddings import Embeddings


class DashScopeTextEmbeddings(Embeddings):
    """使用 document/query 非对称向量化提升教材问答检索。"""

    # 查询端指令引导模型面向中医教材检索，而非通用相似度任务。
    QUERY_INSTRUCTION = "Given a Traditional Chinese Medicine diagnosis question, retrieve relevant passages from a Chinese medical textbook."

    def __init__(self, api_key: str, model: str, dimension: int = 1024) -> None:
        # 保存密钥，仅传给 DashScope SDK，不输出到日志。
        self.api_key = api_key
        # 保存所选嵌入模型名称。
        self.model = model
        # 固定向量维度，保证同一集合内的向量可比较。
        self.dimension = dimension

    def _embed_batch(self, texts: list[str], text_type: str) -> list[list[float]]:
        """按 10 条一批调用原生 SDK，避免接口批量限制。"""
        # 空输入无需发起远程请求。
        if not texts:
            return []
        # 为本次 SDK 请求设置认证密钥。
        dashscope.api_key = self.api_key
        # 用于汇总所有批次的输出向量。
        vectors: list[list[float]] = []
        # 以 10 条文本为单位循环发送。
        for start in range(0, len(texts), 10):
            # 取出当前批次的文本。
            batch = texts[start : start + 10]
            # 准备与 DashScope 原生接口一致的参数。
            request: dict[str, object] = {"model": self.model, "input": batch, "dimension": self.dimension, "output_type": "dense", "text_type": text_type}
            # 仅查询向量添加任务指令。
            if text_type == "query":
                request["instruct"] = self.QUERY_INSTRUCTION
            # 调用百炼文本向量接口。
            response = dashscope.TextEmbedding.call(**request)
            # 非成功状态立即中止，避免写入不完整索引。
            if response.status_code != 200:
                raise RuntimeError(f"百炼向量化失败：{getattr(response, 'message', response)}")
            # 按接口顺序追加每段文本的 dense 向量。
            vectors.extend(item["embedding"] for item in response.output["embeddings"])
        # 返回完整批次的向量列表。
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """将知识库片段编码为 document 向量。"""
        # 文档使用更适合长正文匹配的角色。
        return self._embed_batch(texts, "document")

    def embed_query(self, text: str) -> list[float]:
        """将用户问题编码为 query 向量。"""
        # 查询始终只有一条文本，因此返回第一个向量。
        return self._embed_batch([text], "query")[0]
