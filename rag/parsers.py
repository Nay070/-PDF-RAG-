# -*- coding: utf-8 -*-
"""PDF 解析和切块策略。"""

from __future__ import annotations

import re
from pathlib import Path

import fitz
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class BaselineParser:
    """保留原始的按页提取和固定长度切块方案。"""

    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        # 创建与原方案一致的递归切分器。
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""])

    def parse(self, pdf_path: Path, filename: str, file_hash: str) -> list[Document]:
        """提取每页文本并切成固定字符数片段。"""
        # 加载所有 PDF 页面并剔除没有文本层的页面。
        pages = [page for page in PyPDFLoader(str(pdf_path)).load() if page.page_content.strip()]
        # 对页面文档执行固定长度切块。
        chunks = self.splitter.split_documents(pages)
        # 为每个块补充来源和去重所需元数据。
        for chunk in chunks:
            chunk.metadata.update({"filename": filename, "file_hash": file_hash, "breadcrumb": ""})
        # 返回基线索引所需的片段。
        return chunks


class StructuredParser:
    """识别篇、章、节和小标题，并把路径写入高级索引片段。"""

    # 按教材常见层级定义标题正则表达式。
    HEADING_PATTERNS = [re.compile(r"^(上篇|中篇|下篇).{0,40}$"), re.compile(r"^第[一二三四五六七八九十百0-9]+章.{0,60}$"), re.compile(r"^第[一二三四五六七八九十百0-9]+节.{0,60}$"), re.compile(r"^[一二三四五六七八九十]+、.{0,60}$"), re.compile(r"^（[一二三四五六七八九十]+）.{0,60}$"), re.compile(r"^\d+[\.、].{0,60}$")]

    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        # 创建更小的语义子块切分器。
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=["\n\n", "\n", "。", "！", "？", "；", "：", " ", ""])

    @staticmethod
    def _clean_text(text: str) -> str:
        """规范空白字符，同时保留段落结构。"""
        # 将全角空格和空字节转换为普通可处理字符。
        text = text.replace("\u3000", " ").replace("\x00", "")
        # 合并连续横向空格。
        text = re.sub(r"[ \t]+", " ", text)
        # 将过多空行压缩为单一段落间隔。
        return re.sub(r"\n{3,}", "\n\n", text).strip()

    def _is_heading(self, line: str) -> bool:
        """判断一行文本是否符合任一教材标题模式。"""
        # 空行不是标题；非空行交由正则规则判断。
        return bool(line) and any(pattern.match(line) for pattern in self.HEADING_PATTERNS)

    @staticmethod
    def _update_hierarchy(hierarchy: list[str], heading: str) -> list[str]:
        """根据标题级别更新跨页保留的章节路径。"""
        # 新篇开始时清空旧路径。
        if heading.startswith(("上篇", "中篇", "下篇")):
            return [heading]
        # 新章保留篇级信息，替换章及更低层级。
        if heading.startswith("第") and "章" in heading:
            return hierarchy[:1] + [heading]
        # 新节保留篇和章，替换节及更低层级。
        if heading.startswith("第") and "节" in heading:
            return hierarchy[:2] + [heading]
        # 小标题最多保留四层，防止 metadata 过长。
        return (hierarchy[:3] + [heading])[-4:]

    def parse(self, pdf_path: Path, filename: str, file_hash: str) -> list[Document]:
        """以阅读顺序提取页面，并生成携带章节路径的子块。"""
        # 保存按页解析后的中间文档。
        page_documents: list[Document] = []
        # 跨页保存最近识别出的标题层级。
        hierarchy: list[str] = []
        # 打开 PDF 以使用 PyMuPDF 的排序文本提取。
        with fitz.open(pdf_path) as pdf:
            # 逐页处理整本教材。
            for page_index, page in enumerate(pdf):
                # 按阅读顺序抽取并规范页面文本。
                text = self._clean_text(page.get_text("text", sort=True))
                # 没有可复制文本的封面或图片页不入库。
                if not text:
                    continue
                # 保存当前页不属于标题的正文行。
                body_lines: list[str] = []
                # 逐行分析标题与正文。
                for line in (item.strip() for item in text.splitlines()):
                    # 跳过空白行。
                    if not line:
                        continue
                    # 标题只更新路径，不写入正文。
                    if self._is_heading(line):
                        hierarchy = self._update_hierarchy(hierarchy, line)
                    else:
                        # 普通行加入当前页正文。
                        body_lines.append(line)
                # 重组当前页正文。
                body = "\n".join(body_lines).strip()
                # 只有非空正文才构建 LangChain 文档。
                if body:
                    page_documents.append(Document(page_content=body, metadata={"filename": filename, "file_hash": file_hash, "page": page_index, "breadcrumb": " > ".join(hierarchy), "parser": "pymupdf_heading_v1"}))
        # 将页面文本切分成适合检索的语义子块。
        chunks = self.splitter.split_documents(page_documents)
        # 在正文前重复章节路径，提升标题词和术语的向量命中率。
        for chunk in chunks:
            breadcrumb = chunk.metadata.get("breadcrumb", "")
            if breadcrumb:
                chunk.page_content = f"【{breadcrumb}】\n{chunk.page_content}"
        # 返回高级索引片段。
        return chunks
