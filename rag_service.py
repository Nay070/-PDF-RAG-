# -*- coding: utf-8 -*-
"""旧导入路径兼容层；新代码建议直接导入 rag 包。"""

# 重新导出回答和来源数据对象。
from rag.models import Answer, RetrievalResult, Source
# 重新导出日志函数。
from rag.observability import log_event
# 重新导出新的英文管线类。
from rag.pipeline import AdvancedRAGPipeline, BaselineRAGPipeline, RAGPipeline, RAGService

# 保留最早服务类名，避免旧脚本导入失败。
PDFRAGService = RAGService

# 限制兼容模块的公共导出内容。
__all__ = ["Answer", "RetrievalResult", "Source", "RAGService", "RAGPipeline", "PDFRAGService", "BaselineRAGPipeline", "AdvancedRAGPipeline", "log_event"]
