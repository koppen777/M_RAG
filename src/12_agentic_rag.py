"""
Agentic RAG - Agent动态决策检索
展示Agent如何智能判断是否需要检索知识库
"""
import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from langchain.agents import Tool, AgentExecutor, create_react_agent
from langchain_community.llms import HuggingFacePipeline
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import os
from config.config import (
    LLM_MODEL_PATH, EMBEDDING_MODEL_PATH,
    VECTOR_DB_PATH, TOP_K_RESULTS, TEMPERATURE
)
from datetime import datetime

# 全局变量记录检索次数
retrieval_count = 0

def load_local_llm():
    """加载本地LLM模型"""
    print(f"加载LLM模型: {LLM_MODEL_PATH.split('/')[-1]}")

    tokenizer = AutoTokenizer.from_pretrained(
        LLM_MODEL_PATH,
        trust_remote_code=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=300,
        temperature=TEMPERATURE,
        do_sample=True,
        top_p=0.9,
    )

    return HuggingFacePipeline(pipeline=pipe)

def load_vector_store():
    """加载向量数据库"""
    print("加载向量数据库...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_PATH,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    )

    try:
        vectorstore = FAISS.load_local(
            VECTOR_DB_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )
    except TypeError:
        vectorstore = FAISS.load_local(VECTOR_DB_PATH, embeddings)

    return vectorstore

# 定义工具函数
def knowledge_retrieval(query: str) -> str:
    """从知识库检索相关信息"""
    global retrieval_count
    retrieval_count += 1

    print(f"\n[检索工具被调用] 第 {retrieval_count} 次")
    print(f"检索查询: {query}")

    vectorstore = load_vector_store()
    docs = vectorstore.similarity_search(query, k=TOP_K_RESULTS)

    if not docs:
        return "未找到相关信息"

    # 合并检索结果
    context = "\n\n".join([doc.page_content for doc in docs])
    return f"检索到的相关信息：\n{context}"

def get_current_time(query: str) -> str:
    """获取当前时间"""
    now = datetime.now()
    return f"当前时间是：{now.strftime('%Y年%m月%d日 %H:%M:%S')}"

def calculator(expression: str) -> str:
    """计算数学表达式"""
    try:
        result = eval(expression)
        return f"计算结果：{result}"
    except Exception as e:
        return f"计算错误：{str(e)}"

def create_agentic_rag():
    """创建Agentic RAG系统"""

    # 加载LLM
    llm = load_local_llm()

    # 定义工具集
    tools = [
        Tool(
            name="KnowledgeRetrieval",
            func=knowledge_retrieval,
            description="从知识库检索关于LangChain、RAG、向量数据库等技术的信息。只在需要查询这些专业知识时使用。"
        ),
        Tool(
            name="CurrentTime",
            func=get_current_time,
            description="获取当前的日期和时间。当用户询问时间相关问题时使用。"
        ),
        Tool(
            name="Calculator",
            func=calculator,
            description="计算数学表达式。当需要进行数学计算时使用。"
        )
    ]

    # ReAct提示模板
    template = """你是一个智能助手，可以使用以下工具来回答问题：

{tools}

重要规则：
1. 仔细分析问题，判断是否真的需要使用工具
2. 如果是常识性问题或简单问候，直接回答，不要使用工具
3. 只有在确实需要专业知识、实时信息或计算时才使用工具
4. 使用工具后，基于返回的信息给出最终答案

使用以下格式：

Question: 需要回答的问题
Thought: 分析这个问题，判断是否需要使用工具
Action: 要使用的工具名称，必须是 [{tool_names}] 中的一个
Action Input: 工具的输入参数
Observation: 工具返回的结果
... (可以重复 Thought/Action/Action Input/Observation)
Thought: 我现在知道最终答案了
Final Answer: 对原始问题的最终答案

如果不需要使用工具，直接给出：
Thought: 这是一个简单问题，我可以直接回答
Final Answer: [你的答案]

开始！

Question: {input}
Thought: {agent_scratchpad}"""

    prompt = PromptTemplate(
        template=template,
        input_variables=["tools", "tool_names", "input", "agent_scratchpad"]
    )

    # 创建Agent
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=5,
        handle_parsing_errors=True,
        early_stopping_method="generate"
    )

    return agent_executor

def main():
    print("="*70)
    print("Agentic RAG - Agent动态决策检索演示")
    print("="*70 + "\n")

    # 创建Agentic RAG系统
    agent_rag = create_agentic_rag()
    print("系统初始化完成！\n")

    # 测试问题集 - 设计不同类型的问题
    test_cases = [
        {
            "question": "你好，今天天气不错",
            "expected": "不需要检索",
            "reason": "简单问候，常识性对话"
        },
        {
            "question": "什么是RAG技术？",
            "expected": "需要检索",
            "reason": "专业知识问题"
        },
        {
            "question": "现在几点了？",
            "expected": "不需要检索（使用时间工具）",
            "reason": "实时信息查询"
        },
        {
            "question": "计算 123 + 456",
            "expected": "不需要检索（使用计算器）",
            "reason": "数学计算"
        },
        {
            "question": "LangChain支持哪些向量数据库？",
            "expected": "需要检索",
            "reason": "专业知识问题"
        },
        {
            "question": "1+1等于几？",
            "expected": "不需要检索",
            "reason": "简单常识，可直接回答"
        }
    ]

    print("="*70)
    print("开始测试 - 观察Agent如何智能决策")
    print("="*70 + "\n")

    results = []

    for i, test_case in enumerate(test_cases, 1):
        global retrieval_count
        retrieval_count = 0  # 重置计数

        question = test_case["question"]
        expected = test_case["expected"]
        reason = test_case["reason"]

        print(f"\n{'='*70}")
        print(f"测试 {i}/{len(test_cases)}")
        print(f"{'='*70}")
        print(f"问题: {question}")
        print(f"预期: {expected}")
        print(f"原因: {reason}")
        print(f"{'-'*70}\n")

        try:
            result = agent_rag.invoke({"input": question})
            answer = result.get('output', '无回答')

            # 记录结果
            results.append({
                "question": question,
                "answer": answer,
                "retrieval_used": retrieval_count > 0,
                "retrieval_count": retrieval_count,
                "expected": expected,
                "reason": reason
            })

            print(f"\n[最终回答] {answer}")
            print(f"[检索次数] {retrieval_count} 次")

        except Exception as e:
            print(f"执行出错：{str(e)}")
            results.append({
                "question": question,
                "answer": f"错误: {str(e)}",
                "retrieval_used": False,
                "retrieval_count": 0,
                "expected": expected,
                "reason": reason
            })

        print(f"\n{'='*70}\n")

    # 输出总结
    print("\n" + "="*70)
    print("测试总结 - Agentic RAG 智能决策分析")
    print("="*70 + "\n")

    total_questions = len(results)
    retrieval_used_count = sum(1 for r in results if r['retrieval_used'])
    total_retrievals = sum(r['retrieval_count'] for r in results)

    print(f"总问题数: {total_questions}")
    print(f"触发检索的问题: {retrieval_used_count} ({retrieval_used_count/total_questions*100:.1f}%)")
    print(f"未触发检索的问题: {total_questions - retrieval_used_count} ({(total_questions-retrieval_used_count)/total_questions*100:.1f}%)")
    print(f"总检索次数: {total_retrievals}\n")

    print("详细结果：")
    print(f"{'序号':<4} {'问题':<30} {'检索':<6} {'次数':<4} {'预期':<20}")
    print("-"*70)

    for i, r in enumerate(results, 1):
        retrieval_status = "✓" if r['retrieval_used'] else "✗"
        question_short = r['question'][:28] + ".." if len(r['question']) > 30 else r['question']
        print(f"{i:<4} {question_short:<30} {retrieval_status:<6} {r['retrieval_count']:<4} {r['expected']:<20}")

    print("\n" + "="*70)
    print("关键发现：")
    print("="*70)
    print("1. Agent能够智能判断问题类型")
    print("2. 对于简单问候和常识问题，直接回答，不浪费检索资源")
    print("3. 对于专业知识问题，主动调用知识库检索")
    print("4. 对于时间、计算等问题，使用对应的专用工具")
    print("5. 相比传统RAG（每次都检索），Agentic RAG更高效、更智能")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
