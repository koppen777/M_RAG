"""
示例4：简化版Agent演示
演示基本的工具调用和推理流程
"""
import sys
sys.path.append('..')

from langchain.agents import Tool, AgentExecutor, create_react_agent
from langchain_community.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from config.config import LLM_MODEL_PATH, MAX_LENGTH, TEMPERATURE
import math

def load_local_llm():
    """加载本地LLM模型"""
    print(f"正在加载模型: {LLM_MODEL_PATH}")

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
        max_new_tokens=512,
        temperature=TEMPERATURE,
    )

    return HuggingFacePipeline(pipeline=pipe)

# 定义工具函数
def calculator(expression: str) -> str:
    """计算数学表达式"""
    try:
        result = eval(expression)
        return f"计算结果：{result}"
    except Exception as e:
        return f"计算错误：{str(e)}"

def get_word_length(word: str) -> str:
    """获取单词或句子的长度"""
    return f"'{word}' 的长度是 {len(word)} 个字符"

def main():
    print("="*50)
    print("Agent智能体演示")
    print("="*50 + "\n")

    # 加载模型
    llm = load_local_llm()

    # 定义工具
    tools = [
        Tool(
            name="Calculator",
            func=calculator,
            description="用于计算数学表达式，输入应该是一个有效的Python数学表达式"
        ),
        Tool(
            name="WordLength",
            func=get_word_length,
            description="用于获取文本的长度"
        )
    ]

    # ReAct格式的提示模板
    template = """回答以下问题，你可以使用这些工具：

{tools}

使用以下格式：

Question: 需要回答的问题
Thought: 你应该思考要做什么
Action: 要使用的工具，必须是 [{tool_names}] 中的一个
Action Input: 工具的输入
Observation: 工具返回的结果
... (这个 Thought/Action/Action Input/Observation 可以重复N次)
Thought: 我现在知道最终答案了
Final Answer: 对原始问题的最终答案

开始！

Question: {input}
Thought: {agent_scratchpad}"""

    prompt = PromptTemplate(
        template=template,
        input_variables=["tools", "tool_names", "input", "agent_scratchpad"]
    )

    # 创建agent，启用错误处理
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=3,
        handle_parsing_errors=True
    )

    # 测试问题
    questions = [
        "计算 25 * 4 + 10",
        "LangChain这个词有多少个字符？"
    ]

    print("\n开始测试：\n")

    for question in questions:
        print(f"问题：{question}")
        try:
            result = agent_executor.invoke({"input": question})
            print(f"结果：{result['output']}\n")
        except Exception as e:
            print(f"执行出错：{str(e)}\n")
        print("-"*50 + "\n")

if __name__ == "__main__":
    main()
