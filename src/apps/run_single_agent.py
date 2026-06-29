"""
第一周统一单 Agent 入口。
"""
from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_ROOT))

from workflows.single_agent import build_single_agent


def main() -> None:
    print("=" * 70)
    print("Week 1 - Single Agent 统一入口")
    print("=" * 70)

    bundle = build_single_agent()
    questions = [
        "你好",
        "什么是RAG技术？",
        "计算 25 * 4 + 10",
    ]

    for question in questions:
        bundle.retrieval_tool.reset_stats()
        print(f"\n问题：{question}")
        result = bundle.agent_executor.invoke({"input": question})
        print(f"回答：{result.get('output', '')}")
        print(f"RAG工具调用次数：{bundle.retrieval_tool.retrieval_count}")
        print("-" * 70)


if __name__ == "__main__":
    main()
