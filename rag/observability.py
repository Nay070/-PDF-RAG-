# -*- coding: utf-8 -*-
"""本地结构化日志功能。"""

from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler

from rag.config import LOG_DIR


def get_logger() -> logging.Logger:
    """创建一次滚动日志器，限制单个日志文件大小。"""
    # 确保日志目录在首次调用前存在。
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    # 使用固定名称，方便统一检索所有 RAG 事件。
    logger = logging.getLogger("tcm_rag")
    # 避免 Streamlit 反复重跑时重复添加处理器。
    if not logger.handlers:
        # 记录信息级别及以上事件。
        logger.setLevel(logging.INFO)
        # 到达 2 MB 后轮转，最多保留 3 个历史文件。
        handler = RotatingFileHandler(LOG_DIR / "rag.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        # 每条日志保留时间、级别和 JSON 负载。
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        # 将处理器挂到当前日志器。
        logger.addHandler(handler)
    # 返回可复用的日志器实例。
    return logger


# 在模块载入时初始化日志器。
LOGGER = get_logger()


def log_event(event: str, **fields: object) -> None:
    """写入单行 JSON 事件；调用方不得传入密钥或原始隐私内容。"""
    # 保留事件名并合并调用方指标。
    payload = {"event": event, **fields}
    # 使用 UTF-8 JSON 保存中文指标字段。
    LOGGER.info(json.dumps(payload, ensure_ascii=False, default=str))
