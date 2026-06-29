"""
示例5：Skills技能化Agent架构

核心创新：
- BaseSkill 抽象基类：统一接口规范
- SkillRegistry 注册表：动态管理技能
- 可插拔设计：运行时启用/禁用技能，Agent自动适应

对比普通Tool的优势：
  普通Tool：工具列表写死，无法动态增减
  Skills：注册/注销即可，Agent自动感知可用能力
"""
import sys
sys.path.append('..')

import os
import math
import datetime
from abc import ABC, abstractmethod
from typing import List, Optional
from langchain.agents import Tool, AgentExecutor, create_react_agent
from langchain_community.llms import HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from config.config import (
    LLM_MODEL_PATH, EMBEDDING_MODEL_PATH,
    TOP_K_RESULTS, TEMPERATURE, VECTOR_DB_PATH
)


# ============================================================
# BaseSkill：所有技能的抽象基类
# 统一接口 → 任何Skill都能被Registry管理
# ============================================================
class BaseSkill(ABC):
    """技能抽象基类 - 定义统一接口规范"""

    @property
    @abstractmethod
    def name(self) -> str:
        """技能名称（唯一标识）"""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """技能描述（供Agent理解何时使用）"""
        pass

    @property
    @abstractmethod
    def emoji(self) -> str:
        """技能图标（演示用）"""
        pass

    @abstractmethod
    def run(self, input_text: str) -> str:
        """执行技能核心逻辑"""
        pass

    def as_tool(self) -> Tool:
        """转换为LangChain Tool（统一转换，子类无需重写）"""
        return Tool(name=self.name, func=self.run, description=self.description)

    def info(self) -> dict:
        """返回技能信息摘要（用于展示）"""
        return {
            "name": self.name,
            "emoji": self.emoji,
            "description": self.description,
        }


# ============================================================
# SkillRegistry：技能注册表
# 核心价值：动态管理技能，Agent从Registry获取当前可用工具
# ============================================================
class SkillRegistry:
    """技能注册表 - Skills架构的核心组件"""

    def __init__(self):
        self._skills: dict[str, BaseSkill] = {}
        self._enabled: set[str] = set()

    def register(self, skill: BaseSkill) -> 'SkillRegistry':
        """注册一个技能（链式调用）"""
        self._skills[skill.name] = skill
        self._enabled.add(skill.name)  # 默认启用
        print(f"  [Registry] 注册技能: {skill.emoji} {skill.name}")
        return self

    def enable(self, name: str):
        """启用技能"""
        if name in self._skills:
            self._enabled.add(name)
            print(f"  [Registry] 启用: {name}")

    def disable(self, name: str):
        """禁用技能（不删除，随时可恢复）"""
        self._enabled.discard(name)
        print(f"  [Registry] 禁用: {name}")

    def get_active_tools(self) -> List[Tool]:
        """获取当前所有启用技能的Tool列表（Agent直接使用）"""
        return [self._skills[n].as_tool() for n in self._enabled if n in self._skills]

    def list_all(self) -> List[dict]:
        """列出所有已注册技能及其状态"""
        result = []
        for name, skill in self._skills.items():
            info = skill.info()
            info['enabled'] = name in self._enabled
            result.append(info)
        return result

    def summary(self) -> str:
        """打印技能注册表摘要"""
        lines = ["\n┌─────────────────────────────────────────┐"]
        lines.append(  "│         SkillRegistry 技能注册表        │")
        lines.append(  "├──────────────────────┬────────┬─────────┤")
        lines.append(  "│ 技能名称             │ 图标   │ 状态    │")
        lines.append(  "├──────────────────────┼────────┼─────────┤")
        for info in self.list_all():
            status = "✅ 启用" if info['enabled'] else "⛔ 禁用"
            lines.append(f"│ {info['name']:<20} │  {info['emoji']}   │ {status}  │")
        lines.append(  "└──────────────────────┴────────┴─────────┘")
        return "\n".join(lines)


# ============================================================
# 具体Skill实现
# ============================================================
class RAGSkill(BaseSkill):
    """知识库检索技能"""
    name = "KnowledgeBase"
    description = "从本地知识库检索信息。适合查询RAG、LangChain、向量数据库等技术概念。"
    emoji = "📚"

    def __init__(self, embedding_model_path: str, vector_db_path: str):
        self.vectorstore = None
        embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model_path,
            model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
        )
        if os.path.exists(vector_db_path):
            try:
                self.vectorstore = FAISS.load_local(
                    vector_db_path, embeddings,
                    allow_dangerous_deserialization=True
                )
            except Exception:
                self.vectorstore = FAISS.load_local(vector_db_path, embeddings)

    def run(self, query: str) -> str:
        if self.vectorstore is None:
            return "知识库未加载，请先构建向量数据库。"
        docs = self.vectorstore.similarity_search(query, k=TOP_K_RESULTS)
        return "\n".join(f"[文档{i+1}] {d.page_content.strip()}" for i, d in enumerate(docs))


class CalculatorSkill(BaseSkill):
    """数学计算技能"""
    name = "Calculator"
    description = "计算数学表达式。支持 +/-/*/**, sqrt(), log(), sin() 等。示例：'sqrt(144)'、'2**10'"
    emoji = "🔢"

    def run(self, expression: str) -> str:
        try:
            allowed = {k: v for k, v in math.__dict__.items() if not k.startswith('_')}
            allowed.update({'abs': abs, 'round': round})
            result = eval(expression, {"__builtins__": {}}, allowed)
            return f"计算结果：{expression} = {result}"
        except Exception as e:
            return f"计算失败：{e}"


class TextAnalysisSkill(BaseSkill):
    """文本分析技能"""
    name = "TextAnalysis"
    description = "分析文本统计信息，包括字符数、词数、中文字符数等。"
    emoji = "📝"

    def run(self, text: str) -> str:
        chinese = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
        return (
            f"文本分析结果：\n"
            f"  总字符数：{len(text)}\n"
            f"  词数：{len(text.split())}\n"
            f"  中文字符：{chinese}"
        )


class DateTimeSkill(BaseSkill):
    """时间日期技能"""
    name = "DateTime"
    description = "获取当前日期和时间信息。"
    emoji = "🕐"

    def run(self, _: str) -> str:
        now = datetime.datetime.now()
        weekdays = ['周一','周二','周三','周四','周五','周六','周日']
        return (
            f"当前时间：{now.strftime('%Y年%m月%d日 %H:%M:%S')}  "
            f"{weekdays[now.weekday()]}"
        )


# ============================================================
# SkillsAgent：从Registry动态获取工具
# ============================================================
class SkillsAgent:
    """技能化Agent - 工具列表来自Registry，动态感知可用技能"""

    def __init__(self, llm, registry: SkillRegistry):
        self.llm = llm
        self.registry = registry

    def _build_executor(self) -> AgentExecutor:
        """每次调用前重建（确保使用最新启用的技能）"""
        tools = self.registry.get_active_tools()
        template = """你是一个智能助手，拥有以下工具：

{tools}

格式：
Question: 问题
Thought: 思考
Action: 工具名（必须是 [{tool_names}] 之一）
Action Input: 工具输入
Observation: 结果
Thought: 继续思考
Final Answer: 最终答案（中文）

开始！

Question: {input}
Thought:{agent_scratchpad}"""
        prompt = PromptTemplate(
            template=template,
            input_variables=["tools", "tool_names", "input", "agent_scratchpad"]
        )
        agent = create_react_agent(self.llm, tools, prompt)
        return AgentExecutor(
            agent=agent, tools=tools,
            verbose=True, max_iterations=5,
            handle_parsing_errors=True
        )

    def run(self, question: str) -> str:
        executor = self._build_executor()
        try:
            return executor.invoke({"input": question}).get('output', '无结果')
        except Exception as e:
            return f"执行出错：{e}"


def load_local_llm():
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_PATH, torch_dtype=torch.float16,
        device_map="auto", trust_remote_code=True
    )
    pipe = pipeline(
        "text-generation", model=model, tokenizer=tokenizer,
        max_new_tokens=512, temperature=TEMPERATURE,
        do_sample=True, top_p=0.9,
    )
    return HuggingFacePipeline(pipeline=pipe)


def main():
    print("=" * 60)
    print("Skills技能化Agent架构演示")
    print("=" * 60)

    # ── 第一步：初始化SkillRegistry并注册技能 ──
    print("\n【第一步】初始化SkillRegistry，注册技能：")
    registry = SkillRegistry()
    registry.register(RAGSkill(EMBEDDING_MODEL_PATH, VECTOR_DB_PATH))
    registry.register(CalculatorSkill())
    registry.register(TextAnalysisSkill())
    registry.register(DateTimeSkill())
    print(registry.summary())

    # ── 第二步：加载LLM，创建Agent ──
    print("\n【第二步】加载语言模型...")
    llm = load_local_llm()
    agent = SkillsAgent(llm=llm, registry=registry)

    # ── 第三步：正常使用（4个技能全部启用）──
    print("\n【第三步】全技能模式提问：")
    q1 = "今天几号？同时帮我计算 sqrt(256)"
    print(f"问题：{q1}")
    print(f"答案：{agent.run(q1)}\n")

    # ── 第四步：动态禁用Calculator，展示可插拔 ──
    print("\n【第四步】动态禁用 Calculator 技能：")
    registry.disable("Calculator")
    print(registry.summary())

    q2 = "帮我计算 100 * 99"
    print(f"问题：{q2}")
    print(f"答案：{agent.run(q2)}")
    print("（Agent无Calculator技能，会说明自己无法计算）\n")

    # ── 第五步：重新启用，展示恢复 ──
    print("\n【第五步】重新启用 Calculator：")
    registry.enable("Calculator")
    print(registry.summary())
    print(f"问题：{q2}")
    print(f"答案：{agent.run(q2)}\n")


if __name__ == "__main__":
    main()
