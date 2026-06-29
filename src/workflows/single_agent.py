"""
第一周单 Agent 工作流。

目标：
1. 将 RAG 从主流程降级为工具。
2. 提供统一的 Agent 入口。
3. 为后续 Plan / Reflect / Graph 留出扩展位置。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain.agents import AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate

from runtime_utils import load_local_llm
from tools.calculator_tool import build_calculator_tool
from tools.file_tool import build_file_tool
from tools.rag_tool import KnowledgeRetrievalTool


@dataclass
class SingleAgentBundle:
    """统一返回 Agent 与可观测组件。"""

    agent_executor: AgentExecutor
    retrieval_tool: KnowledgeRetrievalTool


def build_single_agent(
    llm: Any | None = None,
    fast_mode: bool = False,
    verbose: bool = True,
) -> SingleAgentBundle:
    """构建单 Agent 工作流。"""
    if llm is None:
        llm = load_local_llm(max_new_tokens=96 if fast_mode else 256)
    retrieval_tool = KnowledgeRetrievalTool()
    if fast_mode:
        tools = [retrieval_tool.as_tool(), build_calculator_tool()]
        template = """你是一个中文助手。你的目标是尽快决定是否调用工具，并在一次工具调用后立即给出最终答案。

{tools}

规则：
1. 简单问候直接回答。
2. 专业知识问题优先调用 KnowledgeRetrieval。
3. 数学表达式调用 Calculator。
4. 最多只允许一次 Action。
5. 最终答案控制在 3 句内。

格式：
Question: 用户问题
Thought: 你的分析
Action: 工具名，必须是 [{tool_names}] 之一
Action Input: 工具输入
Observation: 工具结果
Thought: 我已经得到最终答案
Final Answer: 最终答案

如果不需要工具：
Thought: 这是一个无需工具的问题
Final Answer: 最终答案

Question: {input}
Thought: {agent_scratchpad}"""
        max_iterations = 1
    else:
        tools = [
            retrieval_tool.as_tool(),
            build_calculator_tool(),
            build_file_tool(),
        ]
        template = """你是一个面向学习项目的中文智能助手，可以使用工具回答问题。

{tools}

决策规则：
1. 简单问候、礼貌回复、明显常识问题，直接回答。
2. 涉及 LangChain、RAG、向量数据库、Agent 等专业知识时，再调用 KnowledgeRetrieval。
3. 涉及数学表达式时，调用 Calculator。
4. 用户明确要求查看本地文件时，调用 LocalFileReader。
5. 工具返回后，基于观察结果给出简洁、明确的中文答案。

请严格使用以下格式：

Question: 用户问题
Thought: 你的分析
Action: 工具名，必须是 [{tool_names}] 之一
Action Input: 工具输入
Observation: 工具结果
...（可重复）
Thought: 我已经得到最终答案
Final Answer: 最终答案

如果不需要工具，直接输出：
Thought: 这是一个无需工具的问题
Final Answer: 最终答案

Question: {input}
Thought: {agent_scratchpad}"""
        max_iterations = 4

    prompt = PromptTemplate(
        template=template,
        input_variables=["tools", "tool_names", "input", "agent_scratchpad"],
    )

    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=verbose,
        max_iterations=max_iterations,
        handle_parsing_errors=True,
    )
    return SingleAgentBundle(
        agent_executor=agent_executor,
        retrieval_tool=retrieval_tool,
    )
