# -*- coding: utf-8 -*-
"""集中读取运行配置和本地存储路径。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

# 定位项目根目录，避免依赖启动命令所在的工作目录。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 定义所有本地持久化数据的根目录。
DATA_DIR = PROJECT_ROOT / "data"
# 定义运行日志的输出目录。
LOG_DIR = PROJECT_ROOT / "logs"
# 限制可用方案名称，避免传入未知索引目录。
ProfileName = Literal["baseline", "advanced"]


def get_int_env(name: str, default: int) -> int:
    """读取整数环境变量；格式错误时安全回退到默认值。"""
    try:
        # 将环境变量转换为整数参数。
        return int(os.getenv(name, str(default)))
    except ValueError:
        # 非法配置不应阻止应用启动。
        return default


def get_bool_env(name: str, default: bool = False) -> bool:
    """读取常见格式的布尔环境变量。"""
    # 统一不同大小写的 true/yes/on 写法。
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ModelSettings:
    """封装模型服务和检索参数；密钥不会写入日志。"""

    deepseek_api_key: str
    dashscope_api_key: str
    chat_model: str
    chat_base_url: str
    embedding_model: str
    retrieval_k: int
    rerank_enabled: bool
    rerank_model: str

    @classmethod
    def load(cls) -> "ModelSettings":
        """从项目根目录的 .env 加载配置。"""
        # 显式读取项目内配置文件，避免污染用户全局环境。
        load_dotenv(PROJECT_ROOT / ".env")
        # 创建不可变配置对象，便于在整次运行中保持一致。
        return cls(
            deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", ""),
            dashscope_api_key=os.getenv("DASHSCOPE_API_KEY", ""),
            chat_model=os.getenv("CHAT_MODEL", "deepseek-chat"),
            chat_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-v4"),
            retrieval_k=get_int_env("RETRIEVAL_K", 5),
            rerank_enabled=get_bool_env("RERANK_ENABLED", False),
            rerank_model=os.getenv("RERANK_MODEL", "qwen3-rerank"),
        )

    @property
    def missing_keys(self) -> list[str]:
        """返回未配置密钥的名称，供 UI 提示用户。"""
        # 建立“变量名称-实际值”映射，避免在错误信息中泄漏密钥值。
        values = (("DEEPSEEK_API_KEY", self.deepseek_api_key), ("DASHSCOPE_API_KEY", self.dashscope_api_key))
        # 仅返回为空的变量名称。
        return [name for name, value in values if not value]


def get_profile_dir(profile: ProfileName) -> Path:
    """为每种方案分配独立数据目录，保证实验互不覆盖。"""
    # 基线和增强方案应写入不同目录。
    return DATA_DIR / profile
