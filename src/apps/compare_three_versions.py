"""
第一周三版本对比：
1. 传统 RAG
2. 规则路由 RAG
3. 单 Agent + Tools
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_ROOT))

from runtime_utils import build_retrieval_qa_chain, load_local_llm, load_vector_store
from tools.rag_tool import KnowledgeRetrievalTool, format_rag_response
from workflows.single_agent import build_single_agent

VERSION_TRADITIONAL = "traditional"
VERSION_RULE = "rule"
VERSION_AGENT = "agent"
ALL_VERSIONS = [VERSION_TRADITIONAL, VERSION_RULE, VERSION_AGENT]


@dataclass
class VersionResult:
    """统一记录对比结果。"""

    name: str
    answer: str
    elapsed: float
    retrieval_count: int
    route_reason: str


class RuleRoutedRAG:
    """规则路由版本，作为 Agent 前的过渡形态。"""

    def __init__(self) -> None:
        self.retrieval_tool = KnowledgeRetrievalTool()

    def reset_stats(self) -> None:
        self.retrieval_tool.reset_stats()

    def needs_retrieval(self, question: str) -> tuple[bool, str]:
        question_lower = question.lower().strip()
        if any(word in question_lower for word in ["你好", "您好", "谢谢", "再见"]):
            return False, "简单问候或礼貌用语"
        if re.search(r"\d+\s*[\+\-\*\/]\s*\d+", question):
            return False, "简单计算"
        if any(
            keyword in question_lower
            for keyword in ["rag", "langchain", "向量", "embedding", "agent", "数据库", "什么是"]
        ):
            return True, "专业知识问题"
        if "？" in question or "?" in question:
            return True, "疑问句默认检索"
        return False, "默认直接回答"

    def answer(self, question: str) -> tuple[str, str]:
        needs_retrieval, reason = self.needs_retrieval(question)
        if not needs_retrieval:
            if re.search(r"\d+\s*[\+\-\*\/]\s*\d+", question):
                return "这是简单计算，建议交给计算工具处理。", reason
            return "这是简单问题，当前规则路由版本直接返回固定回答。", reason
        tool_result = self.retrieval_tool.retrieve(question)
        return tool_result.answer, reason


def run_traditional_rag(question: str, rag_chain) -> VersionResult:
    start_time = time.time()
    result = rag_chain({"query": question})
    elapsed = time.time() - start_time
    formatted = format_rag_response(result)
    return VersionResult(
        name="传统RAG",
        answer=formatted["answer"],
        elapsed=elapsed,
        retrieval_count=1,
        route_reason="每次问题都强制检索",
    )


def run_rule_routed_rag(question: str, workflow: RuleRoutedRAG) -> VersionResult:
    workflow.reset_stats()
    start_time = time.time()
    answer, reason = workflow.answer(question)
    elapsed = time.time() - start_time
    return VersionResult(
        name="规则路由RAG",
        answer=answer,
        elapsed=elapsed,
        retrieval_count=workflow.retrieval_tool.retrieval_count,
        route_reason=reason,
    )


def run_single_agent(question: str, agent_bundle) -> VersionResult:
    agent_bundle.retrieval_tool.reset_stats()
    start_time = time.time()
    result = agent_bundle.agent_executor.invoke({"input": question})
    elapsed = time.time() - start_time
    answer = result.get("output", "")
    if "Agent stopped due to iteration limit" in answer:
        fallback = agent_bundle.retrieval_tool.retrieve(question)
        answer = (
            "Agent 已完成工具决策，但在当前本地小算力环境下未能稳定生成最终总结。"
            f" 检索摘要：{fallback.answer}"
        )
    return VersionResult(
        name="单Agent+Tools",
        answer=answer,
        elapsed=elapsed,
        retrieval_count=agent_bundle.retrieval_tool.retrieval_count,
        route_reason="由 Agent 自主决定是否调用工具",
    )


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="三版本轻量对比入口")
    parser.add_argument(
        "--question",
        default="什么是RAG技术？",
        help="要测试的问题，默认使用一个专业知识问题。",
    )
    parser.add_argument(
        "--category",
        default="专业知识",
        help="问题分类，仅用于打印展示。",
    )
    parser.add_argument(
        "--versions",
        nargs="+",
        choices=ALL_VERSIONS,
        default=ALL_VERSIONS,
        help="只运行指定版本，可选 traditional rule agent。",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=96,
        help="控制生成长度，默认 96 以降低本地推理成本。",
    )
    parser.add_argument(
        "--fast-agent",
        action="store_true",
        help="启用演示专用 fast agent 模式，限制单次工具调用并缩短回答。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 90)
    print("Week 1 - 三版本对比：传统RAG vs 规则路由RAG vs 单Agent+Tools")
    print("=" * 90)

    llm = load_local_llm(max_new_tokens=args.max_new_tokens)
    vectorstore = load_vector_store(auto_build=True)
    rag_chain = None
    rule_routed = None
    agent_bundle = None

    print(f"\n{'=' * 90}")
    print(f"测试问题: {args.question} ({args.category})")
    print(f"运行版本: {', '.join(args.versions)}")
    print(f"{'=' * 90}")

    version_results = []

    if VERSION_TRADITIONAL in args.versions:
        rag_chain = build_retrieval_qa_chain(llm, vectorstore)
        version_results.append(run_traditional_rag(args.question, rag_chain))

    if VERSION_RULE in args.versions:
        rule_routed = RuleRoutedRAG()
        version_results.append(run_rule_routed_rag(args.question, rule_routed))

    if VERSION_AGENT in args.versions:
        agent_bundle = build_single_agent(
            llm=llm,
            fast_mode=args.fast_agent,
            verbose=not args.fast_agent,
        )
        version_results.append(run_single_agent(args.question, agent_bundle))

    for version_result in version_results:
        print(f"\n[{version_result.name}]")
        print(f"回答：{version_result.answer}")
        print(f"耗时：{version_result.elapsed:.2f} 秒")
        print(f"检索次数：{version_result.retrieval_count}")
        print(f"决策说明：{version_result.route_reason}")


if __name__ == "__main__":
    main()
