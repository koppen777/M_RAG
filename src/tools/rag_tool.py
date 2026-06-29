"""
RAG 工具封装。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain.agents import Tool

from runtime_utils import load_vector_store
from config.config import TOP_K_RESULTS


@dataclass
class RAGToolResult:
    """RAG 工具标准输出。"""

    answer: str
    sources: list[str]
    retrieved_docs: list[str]

    def to_text(self) -> str:
        """转为适合 Agent 读取的文本。"""
        doc_lines = "\n".join(f"- {doc[:180]}" for doc in self.retrieved_docs[:2])
        source_lines = "\n".join(f"- {source}" for source in self.sources[:2])
        return (
            f"回答摘要：{self.answer}\n"
            f"检索片段：\n{doc_lines}\n"
            f"来源：\n{source_lines}"
        )


class KnowledgeRetrievalTool:
    """将向量检索封装成可复用 Agent 工具。"""

    def __init__(self) -> None:
        self.vectorstore = load_vector_store(auto_build=True)
        self.retrieval_count = 0

    def reset_stats(self) -> None:
        """重置统计信息。"""
        self.retrieval_count = 0

    def retrieve(self, query: str) -> RAGToolResult:
        """执行检索。"""
        self.retrieval_count += 1
        docs = self.vectorstore.similarity_search(query, k=TOP_K_RESULTS)

        if not docs:
            return RAGToolResult(
                answer="未找到相关知识。",
                sources=[],
                retrieved_docs=[],
            )

        retrieved_docs = [doc.page_content.strip() for doc in docs]
        sources = [
            str(doc.metadata.get("source", "sample_docs.txt"))
            for doc in docs
        ]
        answer = retrieved_docs[0][:200]
        return RAGToolResult(
            answer=answer,
            sources=sources,
            retrieved_docs=retrieved_docs,
        )

    def run(self, query: str) -> str:
        """供 Agent 直接调用。"""
        return self.retrieve(query).to_text()

    def as_tool(self) -> Tool:
        """导出为 LangChain Tool。"""
        return Tool(
            name="KnowledgeRetrieval",
            func=self.run,
            description=(
                "从本地知识库检索 LangChain、RAG、向量数据库、Agent 等技术信息。"
                "仅在问题需要专业知识时使用。"
            ),
        )


def format_rag_response(result: dict[str, Any]) -> dict[str, Any]:
    """将 RetrievalQA 输出转为统一结构。"""
    source_documents = result.get("source_documents", [])
    return {
        "answer": result.get("result", "").strip(),
        "sources": [
            str(doc.metadata.get("source", "sample_docs.txt"))
            for doc in source_documents
        ],
        "retrieved_docs": [
            doc.page_content.strip()
            for doc in source_documents
        ],
    }
