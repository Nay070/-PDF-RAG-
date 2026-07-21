# -*- coding: utf-8 -*-
"""评测命令行入口。"""

import argparse
import json
from pathlib import Path

from rag_evaluation.metrics import DEFAULT_DATASET, build_comparison, run_evaluation

# 创建命令行参数解析器。
parser = argparse.ArgumentParser(description="运行本地 RAG 检索评测")
# 指定运行方案或对比模式。
parser.add_argument("--profile", choices=["baseline", "advanced", "compare"], required=True)
# 允许用户替换默认评测集。
parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)

if __name__ == "__main__":
    # 读取用户传入参数。
    args = parser.parse_args()
    # 对比模式读取历史结果，其余模式执行单方案评测。
    result = build_comparison() if args.profile == "compare" else run_evaluation(args.profile, args.dataset)
    # 使用 UTF-8 JSON 输出结果。
    print(json.dumps(result, ensure_ascii=False, indent=2))
