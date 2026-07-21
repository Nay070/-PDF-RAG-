# -*- coding: utf-8 -*-
"""基线与增强 RAG 管线，以及统一服务入口。"""

from __future__ import annotations

import hashlib
import shutil
import time
from pathlib import Path
from typing import Iterable

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from rag.config import ModelSettings, ProfileName, get_int_env, get_profile_dir
from rag.embeddings import DashScopeTextEmbeddings
from rag.models import Answer, RetrievalResult, Source
from rag.observability import log_event
from rag.parsers import BaselineParser, StructuredParser
from rag.retrievers import LocalBM25Index, diversify_by_section, reciprocal_rank_fusion, rerank_or_fallback


class RAGPipeline:
    """实现单个方案的 PDF 入库、检索、上下文构造和回答生成。"""

    def __init__(self, profile: ProfileName) -> None:
        # 保存当前方案名称。
        self.profile = profile
        # 读取一次运行期模型配置。
        self.settings = ModelSettings.load()
        # 获取方案独立的本地目录。
        self.profile_dir = get_profile_dir(profile)
        # 定义保存上传原文的目录。
        self.upload_dir = self.profile_dir / "uploads"
        # 定义保存 Chroma 数据的目录。
        self.chroma_dir = self.profile_dir / "chroma"
        # 确保上传目录存在。
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        # 确保向量目录存在。
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        # 创建使用 DashScope 原生协议的嵌入器。
        self.embeddings = DashScopeTextEmbeddings(self.settings.dashscope_api_key or "not-configured", self.settings.embedding_model)
        # 打开或创建本方案的持久化 Chroma 集合。
        self.vectorstore = self._open_vectorstore()

    def _open_vectorstore(self) -> Chroma:
        """打开独立集合，避免 baseline 和 advanced 的向量混合。"""
        # 以方案名称拼出稳定集合名。
        collection_name = f"tcm_{self.profile}_v1"
        # 返回绑定嵌入函数和本地目录的 Chroma 对象。
        return Chroma(collection_name=collection_name, embedding_function=self.embeddings, persist_directory=str(self.chroma_dir))

    @property
    def is_configured(self) -> bool:
        """两种服务密钥均已配置时才能执行入库或问答。"""
        # 缺失列表为空代表配置完整。
        return not self.settings.missing_keys

    @property
    def config_message(self) -> str:
        """返回 UI 可展示的缺失变量名。"""
        # 用中文顿号连接多个缺失变量。
        return "、".join(self.settings.missing_keys)

    def document_count(self) -> int:
        """返回当前方案已持久化片段数。"""
        # 将 Chroma 私有 count 调用隔离在这一处。
        return self.vectorstore._collection.count()

    def sources(self) -> list[str]:
        """返回当前方案中所有不重复的原始文件名。"""
        # 只读取元数据，避免加载完整正文。
        records = self.vectorstore.get(include=["metadatas"])
        # 提取文件名并排序后返回。
        return sorted({metadata.get("filename", "未知文件") for metadata in records["metadatas"] if metadata})

    @staticmethod
    def _sha256(file_path: Path) -> str:
        """以流式方式计算文件哈希，避免大 PDF 占满内存。"""
        # 创建 SHA-256 状态对象。
        digest = hashlib.sha256()
        # 以二进制只读方式打开 PDF。
        with file_path.open("rb") as file:
            # 按 1 MB 读取直到文件结束。
            for block in iter(lambda: file.read(1024 * 1024), b""):
                # 将当前数据块加入哈希计算。
                digest.update(block)
        # 返回十六进制哈希字符串。
        return digest.hexdigest()

    def _already_imported(self, file_hash: str) -> bool:
        """根据完整文件哈希检查是否重复导入。"""
        # 只查询一条匹配记录即可判断。
        result = self.vectorstore.get(where={"file_hash": file_hash}, limit=1)
        # 有标识说明同一文件已入库。
        return bool(result["ids"])

    def _copy_original(self, source_path: Path, original_name: str, file_hash: str) -> Path:
        """复制上传临时文件，确保浏览器会话结束后原文仍可追溯。"""
        # 使用哈希前缀防止同名文件互相覆盖。
        destination = self.upload_dir / f"{file_hash[:12]}_{Path(original_name).name}"
        # 仅在不存在时复制，避免重复磁盘写入。
        if not destination.exists():
            shutil.copy2(source_path, destination)
        # 返回持久化后的本地原文路径。
        return destination

    def _build_chunks(self, pdf_path: Path, filename: str, file_hash: str) -> list[Document]:
        """由子类实现各自的解析和切块策略。"""
        raise NotImplementedError

    def ingest(self, upload_path: Path, original_name: str) -> tuple[int, str]:
        """完成原文复制、解析、向量化和持久化。"""
        # 在调用任何外部模型前检查密钥。
        if not self.is_configured:
            raise ValueError(f"请先在 .env 配置：{self.config_message}。")
        # 拒绝非 PDF 文件。
        if upload_path.suffix.lower() != ".pdf":
            raise ValueError("仅支持 PDF 文件。")
        # 记录总耗时起点。
        started = time.perf_counter()
        # 计算上传文件的内容哈希。
        file_hash = self._sha256(upload_path)
        # 重复文件不重复支付向量化成本。
        if self._already_imported(file_hash):
            return 0, f"[{self.profile}] 《{original_name}》已存在，已跳过。"
        # 保存可长期追溯的 PDF 原文副本。
        pdf_path = self._copy_original(upload_path, original_name, file_hash)
        # 使用当前方案生成文本片段。
        chunks = self._build_chunks(pdf_path, Path(original_name).name, file_hash)
        # 不能解析出文本时提示用户 OCR。
        if not chunks:
            raise ValueError("未提取到可检索文本；该 PDF 可能需要 OCR。")
        # 为每个片段生成稳定且方案隔离的标识。
        ids = [f"{file_hash}:{self.profile}:{index}" for index in range(len(chunks))]
        # 把检索去重和方案信息补入 metadata。
        for chunk, chunk_id in zip(chunks, ids):
            chunk.metadata.update({"chunk_id": chunk_id, "profile": self.profile})
        # 触发嵌入并将片段写入本地 Chroma。
        self.vectorstore.add_documents(chunks, ids=ids)
        # 给高级方案预留导入后的额外索引构建步骤。
        self._after_ingest()
        # 记录完整入库耗时。
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        # 写入不含密钥和正文的运行事件。
        log_event("ingest_complete", profile=self.profile, filename=original_name, file_hash=file_hash[:12], chunks=len(chunks), elapsed_ms=elapsed_ms)
        # 返回 UI 需要的数量和成功提示。
        return len(chunks), f"[{self.profile}] 《{original_name}》已建立 {len(chunks)} 个片段。"

    def _after_ingest(self) -> None:
        """基线方案无额外操作；高级方案覆盖此方法重建 BM25。"""

    def clear(self) -> None:
        """只清除当前方案的向量集合和原文副本。"""
        # 删除当前方案自己的 Chroma 集合。
        self.vectorstore.delete_collection()
        # 删除当前方案自己的原文目录。
        shutil.rmtree(self.upload_dir, ignore_errors=True)
        # 重新创建上传目录。
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        # 创建新的空向量集合对象。
        self.vectorstore = self._open_vectorstore()
        # 记录删除事件。
        log_event("knowledge_base_cleared", profile=self.profile)

    def retrieve(self, question: str, k: int | None = None) -> list[RetrievalResult]:
        """基线检索：只执行 Dense 相似度搜索。"""
        # 使用传入 k 或全局默认 Top-K。
        limit = k or self.settings.retrieval_k
        # 让 Chroma 执行向量相似度检索。
        matches = self.vectorstore.similarity_search_with_relevance_scores(question, k=limit)
        # 将分数限制在 UI 易理解的 0 到 1 区间。
        return [RetrievalResult(document, max(0.0, min(1.0, score))) for document, score in matches]

    @staticmethod
    def _build_context(results: Iterable[RetrievalResult]) -> str:
        """构建带编号、页码和章节路径的 LLM 上下文。"""
        # 保存每个资料块的格式化文本。
        blocks = []
        # 依序给资料分配 S1、S2 等引用编号。
        for index, result in enumerate(results, start=1):
            # 取出原始 LangChain 文档。
            document = result.document
            # 将零基物理页转为用户可读的一基页码。
            page = int(document.metadata.get("page", 0)) + 1
            # 获取结构化方案写入的章节路径。
            breadcrumb = document.metadata.get("breadcrumb", "")
            # 仅在存在路径时附加分隔符。
            trail = f"｜{breadcrumb}" if breadcrumb else ""
            # 拼接来源头与正文。
            blocks.append(f"[资料 S{index}｜{document.metadata.get('filename', '未知文件')}｜PDF 第 {page} 页{trail}]\n{document.page_content}")
        # 用空行隔开不同证据片段。
        return "\n\n".join(blocks)

    def ask(self, question: str, history: list[BaseMessage] | None = None) -> Answer:
        """检索证据后调用 DeepSeek 生成严格受资料约束的回答。"""
        # 未配置时不允许发起模型请求。
        if not self.is_configured:
            raise ValueError(f"请先在 .env 配置：{self.config_message}。")
        # 空索引无法产生可靠答案。
        if self.document_count() == 0:
            raise ValueError("知识库为空，请先导入 PDF。")
        # 记录问答整体耗时起点。
        started = time.perf_counter()
        # 获取当前方案的证据片段。
        results = self.retrieve(question)
        # 定义约束模型忠实引用教材的系统提示词。
        prompt = ChatPromptTemplate.from_messages([("system", """你是严谨的中医诊断学教材研读助手，只能依据参考资料回答。
1. 先给出直接结论，再解释依据；涉及证候时优先说明表现、舌象、脉象、病机和鉴别点。
2. 关键结论标注资料编号，例如 [S1]；资料不足时明确说明“导入资料未提供足够依据”。
3. 不得编造页码、引文或把外部知识伪装成教材内容。
4. 本系统仅用于学习，不对真实患者作出诊断、处方或替代医疗建议。"""), MessagesPlaceholder("history", optional=True), ("human", "【参考资料】\n{context}\n\n【问题】\n{question}")])
        # 创建 DeepSeek 的 OpenAI 兼容聊天客户端。
        llm = ChatOpenAI(model=self.settings.chat_model, api_key=self.settings.deepseek_api_key, base_url=self.settings.chat_base_url, temperature=0.15)
        # 将提示词、模型和文本解析器串成 LCEL 管线并执行。
        text = (prompt | llm | StrOutputParser()).invoke({"question": question, "context": self._build_context(results), "history": (history or [])[-8:]})
        # 将内部检索结果转换为 UI 可展示的来源对象。
        sources = [Source(filename=item.document.metadata.get("filename", "未知文件"), pdf_page=int(item.document.metadata.get("page", 0)) + 1, score=item.score, excerpt=" ".join(item.document.page_content.split())[:260], breadcrumb=item.document.metadata.get("breadcrumb", "")) for item in results]
        # 记录问答耗时和候选数量。
        log_event("question_answered", profile=self.profile, question_chars=len(question), result_count=len(results), elapsed_ms=round((time.perf_counter() - started) * 1000))
        # 返回回答和可追溯来源。
        return Answer(text, sources, self.profile)


class BaselineRAGPipeline(RAGPipeline):
    """原始固定切块和 Dense 检索方案。"""

    def __init__(self) -> None:
        # 初始化基线方案的公共能力。
        super().__init__("baseline")
        # 创建保留原始参数的解析器。
        self.parser = BaselineParser(get_int_env("BASELINE_CHUNK_SIZE", 900), get_int_env("BASELINE_CHUNK_OVERLAP", 150))

    def _build_chunks(self, pdf_path: Path, filename: str, file_hash: str) -> list[Document]:
        # 委托基线解析器执行原始切块逻辑。
        return self.parser.parse(pdf_path, filename, file_hash)


class AdvancedRAGPipeline(RAGPipeline):
    """结构化切块、混合检索、可选重排和上下文多样化方案。"""

    def __init__(self) -> None:
        # 初始化增强方案的公共能力。
        super().__init__("advanced")
        # 创建结构化解析器。
        self.parser = StructuredParser(get_int_env("ADVANCED_CHUNK_SIZE", 560), get_int_env("ADVANCED_CHUNK_OVERLAP", 90))
        # 读取 Dense 初始召回数量。
        self.dense_k = get_int_env("DENSE_RECALL_K", 30)
        # 读取 BM25 初始召回数量。
        self.bm25_k = get_int_env("BM25_RECALL_K", 30)
        # 打开高级方案自己的持久化 BM25 索引。
        self.bm25_index = LocalBM25Index(self.profile_dir / "bm25_documents.json")

    def _build_chunks(self, pdf_path: Path, filename: str, file_hash: str) -> list[Document]:
        # 委托结构化解析器生成带标题路径的子块。
        return self.parser.parse(pdf_path, filename, file_hash)

    def _after_ingest(self) -> None:
        """从已写入 Chroma 的全部高级片段重建 BM25。"""
        # 读取正文和元数据以构建词法索引原料。
        records = self.vectorstore.get(include=["documents", "metadatas"])
        # 恢复 LangChain 文档并排除空正文。
        documents = [Document(page_content=text, metadata=metadata or {}) for text, metadata in zip(records["documents"], records["metadatas"]) if text]
        # 持久化最新 BM25 索引。
        self.bm25_index.rebuild(documents)

    def clear(self) -> None:
        """清空向量库后同步清空 BM25 原料。"""
        # 先执行公共的 Chroma 与原文清理。
        super().clear()
        # 再清理高级方案的词法索引文件。
        self.bm25_index.clear()

    def retrieve(self, question: str, k: int | None = None) -> list[RetrievalResult]:
        """融合 Dense 与 BM25 候选，并可选重排后构造多样化上下文。"""
        # 记录高级检索耗时起点。
        started = time.perf_counter()
        # 确定最终返回的上下文块数。
        limit = k or self.settings.retrieval_k
        # 调用父类执行更大的 Dense 初始召回。
        dense_results = super().retrieve(question, self.dense_k)
        # 执行本地 BM25 初始召回。
        bm25_results = self.bm25_index.search(question, self.bm25_k)
        # 使用 RRF 融合两种排名。
        fused_results = reciprocal_rank_fusion(dense_results, bm25_results)
        # 对前 20 个融合候选进行可选重排。
        reranked_results = rerank_or_fallback(question, fused_results[:20], limit, self.settings.dashscope_api_key, self.settings.rerank_model, self.settings.rerank_enabled)
        # 限制单一章节占据太多最终上下文。
        selected = diversify_by_section(reranked_results, limit)
        # 记录每层候选规模和耗时。
        log_event("retrieve_complete", profile=self.profile, query_chars=len(question), dense_candidates=len(dense_results), bm25_candidates=len(bm25_results), fused_candidates=len(fused_results), returned=len(selected), elapsed_ms=round((time.perf_counter() - started) * 1000))
        # 返回最终证据片段。
        return selected


class RAGService:
    """统一持有两套独立管线，供 UI 和评测模块调用。"""

    def __init__(self) -> None:
        # 创建保持原始逻辑的基线方案。
        self.baseline = BaselineRAGPipeline()
        # 创建使用结构化和混合检索的增强方案。
        self.advanced = AdvancedRAGPipeline()

    def get(self, profile: ProfileName) -> RAGPipeline:
        """根据名称返回对应管线。"""
        # baseline 显式返回基线，其余合法值为 advanced。
        return self.baseline if profile == "baseline" else self.advanced

    def stats(self) -> dict[str, dict[str, object]]:
        """返回两套方案的片段数和已导入书籍，用于 UI 概览。"""
        # 逐个收集管线状态。
        return {name: {"chunks": pipeline.document_count(), "books": pipeline.sources()} for name, pipeline in (("baseline", self.baseline), ("advanced", self.advanced))}
