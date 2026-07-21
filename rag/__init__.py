"""本地 PDF RAG 核心包。"""

# 暴露常用数据对象。
from rag.models import Answer, RetrievalResult, Source
# 暴露统一服务入口。
from rag.pipeline import RAGService

# 限制包的公共导出接口。
__all__ = ["Answer", "RetrievalResult", "RAGService", "Source"]
