# -*- coding: utf-8 -*-
"""检索评测、指标汇总和结果对比。"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from rag.config import PROJECT_ROOT, ProfileName
from rag.observability import log_event
from rag.pipeline import RAGService

# 定义评测数据和结果的本地目录。
EVAL_DIR = PROJECT_ROOT / "eval"
# 定义默认评测集位置。
DEFAULT_DATASET = EVAL_DIR / "tcm_diagnosis_eval.json"


@dataclass
class QueryMetric:
    """保存一题的命中排名、耗时和召回页码。"""

    id: str
    question: str
    reciprocal_rank: float
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    latency_ms: int
    retrieved_pages: list[int]


def _is_relevant(text: str, page: int, item: dict) -> bool:
    """页码命中优先；页码偏移时以全部关键术语作为后备判断。"""
    # 读取人工标注的物理页码。
    expected_pages = item.get("expected_physical_pages", [])
    # 物理页码相同即判为相关。
    if page in expected_pages:
        return True
    # 读取该题要求的关键术语。
    expected_terms = item.get("expected_terms", [])
    # 所有关键术语出现时也判为相关。
    return bool(expected_terms) and all(term in text for term in expected_terms)


def run_evaluation(profile: ProfileName, dataset_path: Path = DEFAULT_DATASET, k: int = 5) -> dict:
    """只比较检索质量，不调用聊天模型。"""
    # 加载人工标注题目。
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    # 打开指定方案的本地索引。
    pipeline = RAGService().get(profile)
    # 检查评测所需密钥。
    if not pipeline.is_configured:
        raise ValueError(f"缺少配置：{pipeline.config_message}")
    # 空索引不能进行有意义的评测。
    if pipeline.document_count() == 0:
        raise ValueError(f"{profile} 索引为空，请先导入 PDF。")
    # 保存每道题的明细指标。
    rows: list[QueryMetric] = []
    # 逐题执行同样的检索流程。
    for item in dataset:
        # 记录单题检索开始时间。
        started = time.perf_counter()
        # 获取前 K 个候选片段。
        results = pipeline.retrieve(item["question"], k)
        # 计算本题总耗时。
        latency_ms = round((time.perf_counter() - started) * 1000)
        # 初始化首个相关文档排名。
        rank = 0
        # 保存所有召回页面，方便事后诊断。
        pages: list[int] = []
        # 依序检查每个候选。
        for index, result in enumerate(results, start=1):
            # 将零基页码转换为用户可读页码。
            page = int(result.document.metadata.get("page", 0)) + 1
            # 记录当前候选页码。
            pages.append(page)
            # 仅记录第一个相关候选的排名。
            if not rank and _is_relevant(result.document.page_content, page, item):
                rank = index
        # 保存本题的各项指标。
        rows.append(QueryMetric(item["id"], item["question"], 1 / rank if rank else 0.0, float(rank == 1), float(bool(rank and rank <= 3)), float(bool(rank and rank <= 5)), latency_ms, pages))
    # 汇总平均排名质量、召回率和耗时。
    summary = {"profile": profile, "dataset": dataset_path.name, "timestamp": datetime.now().isoformat(timespec="seconds"), "questions": len(rows), "metrics": {"MRR@5": round(statistics.mean(row.reciprocal_rank for row in rows), 4), "Recall@1": round(statistics.mean(row.hit_at_1 for row in rows), 4), "Recall@3": round(statistics.mean(row.hit_at_3 for row in rows), 4), "Recall@5": round(statistics.mean(row.hit_at_5 for row in rows), 4), "mean_latency_ms": round(statistics.mean(row.latency_ms for row in rows), 1)}, "details": [asdict(row) for row in rows]}
    # 确保评测目录存在。
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    # 将该方案结果写入独立 JSON 文件。
    (EVAL_DIR / f"results_{profile}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    # 记录聚合指标而不记录完整题目内容。
    log_event("evaluation_complete", profile=profile, **summary["metrics"])
    # 返回给命令行和 UI 展示。
    return summary


def build_comparison() -> dict:
    """读取两份评测结果并计算 advanced 相对 baseline 的绝对变化。"""
    # 定位两套方案的结果文件。
    paths = {profile: EVAL_DIR / f"results_{profile}.json" for profile in ("baseline", "advanced")}
    # 任一结果缺失时阻止生成不完整对比。
    if not all(path.exists() for path in paths.values()):
        raise FileNotFoundError("请先分别运行 baseline 和 advanced 评测。")
    # 读取两份指标结果。
    results = {profile: json.loads(path.read_text(encoding="utf-8")) for profile, path in paths.items()}
    # 对每个指标计算增强方案与基线的差值。
    comparison = {metric: {"baseline": results["baseline"]["metrics"][metric], "advanced": results["advanced"]["metrics"][metric], "delta": round(results["advanced"]["metrics"][metric] - results["baseline"]["metrics"][metric], 4)} for metric in results["baseline"]["metrics"]}
    # 组织最终报告对象。
    output = {"baseline": results["baseline"]["metrics"], "advanced": results["advanced"]["metrics"], "comparison": comparison}
    # 持久化对比报告。
    (EVAL_DIR / "comparison.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    # 返回给 UI 或命令行。
    return output
